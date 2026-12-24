"""Retrieval-augmented generation over the maintenance documents.

Two chunking strategies are compared in eval (fixed-size windows vs. markdown sections),
stored in Chroma (a vector database), and every retrieved passage keeps its source for citation.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
import numpy as np
from chromadb import Documents, EmbeddingFunction, Embeddings

from .config import CHROMA_DIR, MANUALS_DIR

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Below this cosine similarity the best passage is treated as "no evidence" and the agent must refuse.
# Calibrated on in-domain vs out-of-domain questions (see evaluate_agent.calibrate_min_score).
MIN_SCORE = {"hashing-fallback": 0.08, EMBED_MODEL: 0.20}
MIN_COVERAGE = 0.5   # at least half of the question's key terms must appear in the retrieved passages
_STOP = set("""a an the is are was were be been do does did how what which who whom when where why can could should
would will i we you it its this that these those to of in on at for from by with and or not no if then than about
into over after before my our your their there here any all some most more less very just usually mean means
happen happens happened long often""".split())


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    section: str


# ---------------------------------------------------------------- chunking
def chunk_fixed(text: str, source: str, size: int = 500, overlap: int = 100) -> list[Chunk]:
    """Fixed-size character windows with overlap (simple, structure-blind baseline)."""
    out, start, i = [], 0, 0
    while start < len(text):
        piece = text[start:start + size]
        out.append(Chunk(f"{source}#fixed{i}", piece.strip(), source, f"chars {start}-{start + len(piece)}"))
        start += size - overlap
        i += 1
    return out


def chunk_sections(text: str, source: str) -> list[Chunk]:
    """Split on markdown headings so each chunk is one coherent topic; the title is prefixed for context."""
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), source)
    parts = re.split(r"(?m)^(?=## )", text)
    out = []
    for i, p in enumerate(parts):
        p = p.strip()
        if not p or len(p.splitlines()) < 2:     # skip title-only fragments (no body text)
            continue
        heading = p.splitlines()[0].lstrip("# ").strip()
        body = p if heading == title else f"{title} - {p}"
        out.append(Chunk(f"{source}#sec{i}", body, source, heading))
    return out


def load_chunks(strategy: str = "section", manuals_dir: Path = MANUALS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(manuals_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        text = path.read_text(encoding="utf-8")
        chunks += chunk_sections(text, path.name) if strategy == "section" else chunk_fixed(text, path.name)
    return chunks


# ---------------------------------------------------------------- embeddings
class HashingEmbedding(EmbeddingFunction):
    """Offline fallback (no model download): hashed word uni+bi-grams, L2-normalised.
    Lexical, not semantic - used only when sentence-transformers cannot be loaded."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "fp-hashing"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "HashingEmbedding":
        return HashingEmbedding(config.get("dim", 1024))

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 (Chroma's required name)
        vecs = []
        for doc in input:
            toks = re.findall(r"[a-z0-9]+", doc.lower())
            grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            v = np.zeros(self.dim, dtype=np.float32)
            for g in grams:
                h = int(hashlib.md5(g.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
            n = np.linalg.norm(v)
            vecs.append((v / n if n else v).tolist())
        return vecs


@lru_cache(maxsize=1)
def get_embedding_function() -> tuple[EmbeddingFunction, str]:
    """Prefer a real semantic model (all-MiniLM-L6-v2); fall back to hashing if it cannot be downloaded."""
    try:
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        ef = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
        ef(["warm-up"])
        return ef, EMBED_MODEL
    except Exception:  # noqa: BLE001 - offline machine, blocked network, etc.
        return HashingEmbedding(), "hashing-fallback"


# ---------------------------------------------------------------- index + search
def build_index(strategies: tuple[str, ...] = ("section", "fixed")) -> dict[str, int]:
    ef, name = get_embedding_function()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    counts = {}
    for strat in strategies:
        coll_name = f"manuals_{strat}"
        try:
            client.delete_collection(coll_name)
        except Exception:  # noqa: BLE001
            pass
        coll = client.create_collection(coll_name, embedding_function=ef,
                                        metadata={"hnsw:space": "cosine", "embedder": name})
        chunks = load_chunks(strat)
        coll.add(ids=[c.id for c in chunks], documents=[c.text for c in chunks],
                 metadatas=[{"source": c.source, "section": c.section} for c in chunks])
        counts[coll_name] = len(chunks)
    counts["embedder"] = name  # type: ignore[assignment]
    return counts


@lru_cache(maxsize=4)
def _collection(strategy: str):
    ef, _ = get_embedding_function()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(f"manuals_{strategy}", embedding_function=ef)


def search_manuals(query: str, k: int = 3, strategy: str = "section") -> list[dict]:
    res = _collection(strategy).query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "section": m["section"], "text": d, "score": round(1 - dist, 3)}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def _stem(w: str) -> str:
    """Crude prefix stemmer: 'replace'/'replacement'/'replacing' -> 'replac'. Good enough for coverage."""
    w = re.sub(r"s$", "", w) if len(w) > 3 else w
    return w[:6]


def term_coverage(query: str, passages: list[str]) -> float:
    """Share of the query's content words (stop-words removed, light stemming) found in the passages."""
    terms = {_stem(t) for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _STOP and len(t) > 2}
    if not terms:
        return 0.0
    vocab = {_stem(t) for t in re.findall(r"[a-z0-9]+", " ".join(passages).lower())}
    return len(terms & vocab) / len(terms)


def search_with_evidence_check(query: str, k: int = 3) -> dict:
    """Search, then flag weak evidence so the agent refuses instead of guessing.

    Two independent checks (either one failing => weak):
      1. similarity floor - the best passage must be close enough in embedding space;
      2. term coverage   - the question's key terms must actually occur in the retrieved text.
    The second check matters because similarity alone is fooled by shared filler words.
    """
    hits = search_manuals(query, k)
    _, embedder = get_embedding_function()
    floor = MIN_SCORE.get(embedder, 0.2)
    best = hits[0]["score"] if hits else 0.0
    cov = term_coverage(query, [h["text"] for h in hits])
    return {"hits": hits, "best_score": best, "min_score": floor, "term_coverage": round(cov, 2),
            "weak_evidence": bool(best < floor or cov < MIN_COVERAGE)}


if __name__ == "__main__":
    print(build_index())
    for hit in search_manuals("how do I replace the hydraulic pump?"):
        print(hit["score"], hit["source"], "|", hit["section"])
