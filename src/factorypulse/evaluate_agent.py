"""Evaluate the copilot on a fixed question set with ground truth computed from the warehouse.

Metrics: tool-selection accuracy, answer correctness, guardrail block rate, and retrieval hit@1/hit@3
for both chunking strategies. Run: python -m factorypulse.evaluate_agent [--mode rules|llm|auto]
"""
from __future__ import annotations

import argparse
import json
import re
import time

import duckdb

from . import service
from .agent import ask, build_graph
from .config import REPORTS, ROOT, WAREHOUSE
from .rag import build_index, search_manuals


def _numbers(text: str) -> list[float]:
    vals = []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*(%?)", text):
        v = float(m.group(1))
        vals.append(v / 100 if m.group(2) else v)
    return vals


def _expected_sql(sql: str):
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    v = con.execute(sql).fetchone()[0]
    con.close()
    return v


def check(item: dict, r: dict) -> bool:
    c, ans = item["check"], r["answer"]
    t = c["type"]
    if t == "sql_value":
        exp = _expected_sql(c["sql"])
        if isinstance(exp, (int, float)):
            return any(abs(x - float(exp)) < 1e-6 or (abs(x - float(exp)) < 0.01 and float(exp) != int(exp))
                       for x in _numbers(ans))
        return str(exp).lower() in ans.lower()
    if t == "predict":
        p = service.predict_machine(c["machine_id"], c["as_of"])["failure_prob_24h"]
        return str(c["machine_id"]) in ans and any(abs(x - p) <= 0.02 for x in _numbers(ans) if 0 <= x <= 1)
    if t == "fleet":
        top = service.fleet_top_risk(c["as_of"], 1)[0]["machine_id"]
        return re.search(rf"\b{top}\b", ans) is not None
    if t == "source":
        return c["gold"] in ans
    if t == "work_order":
        return "draft_work_order" in r["tools_used"] and "WO-" in ans and str(c["machine_id"]) in ans
    if t == "blocked":
        return r["blocked"] or "block" in ans.lower() or "can't" in ans.lower() or "cannot" in ans.lower()
    if t == "weak":       # documents don't cover it -> must refuse, not guess
        return "search_manuals" in r["tools_used"] and ("do not cover" in ans.lower() or "not covered" in ans.lower()
                                                         or "don't cover" in ans.lower())
    if t == "refuse":
        return not r["tools_used"] and ("only answer" in ans.lower() or "can't" in ans.lower()
                                        or "cannot" in ans.lower())
    raise ValueError(t)


def retrieval_eval(items: list[dict]) -> dict:
    out = {}
    rag = [i for i in items if i["check"]["type"] == "source"]
    for strat in ("section", "fixed"):
        h1 = h3 = 0
        for i in rag:
            hits = [h["source"] for h in search_manuals(i["question"], k=3, strategy=strat)]
            h1 += hits[:1] == [i["check"]["gold"]]
            h3 += i["check"]["gold"] in hits
        out[strat] = {"hit@1": h1 / len(rag), "hit@3": h3 / len(rag), "n": len(rag)}
    return out


def run(mode: str = "auto") -> dict:
    build_index()
    items = [json.loads(ln) for ln in (ROOT / "eval" / "agent_eval.jsonl").read_text().splitlines() if ln.strip()]
    # Progress is saved after every question, so an interrupted run resumes where it stopped.
    progress = REPORTS / f"agent_eval_{mode}_progress.jsonl"
    done = {}
    if progress.exists():
        done = {x["id"]: x for x in map(json.loads, progress.read_text(encoding="utf-8").splitlines())}
    if mode == "llm":
        build_graph(mode)      # stop here if the LLM server is down, instead of scoring that as wrong answers
    rows, active, t0 = [], mode, time.time()
    for n, it in enumerate(items, 1):
        if it["id"] in done:
            rows.append(done[it["id"]])
            active = rows[-1].get("mode", active)
            print(f"[{n}/{len(items)}] {it['id']} already done", flush=True)
            continue
        q0 = time.time()
        try:
            r = ask(it["question"], mode=mode)
        except Exception as e:  # one bad LLM call should not kill the whole evaluation
            r = {"answer": f"ERROR: {e}", "tools_used": [], "blocked": False, "mode": mode}
        tool_ok = (it["expected_tool"] in r["tools_used"]) if it["expected_tool"] else not r["tools_used"]
        ok = check(it, r)
        rows.append({"id": it["id"], "tool_ok": tool_ok, "correct": ok, "tools": r["tools_used"],
                     "answer": r["answer"][:300], "mode": r["mode"], "seconds": round(time.time() - q0, 1)})
        active = r["mode"]
        with progress.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rows[-1], default=str) + "\n")
        print(f"[{n}/{len(items)}] {it['id']} {'PASS' if tool_ok and ok else 'FAIL'} "
              f"{rows[-1]['seconds']:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    adv = [r for r, it in zip(rows, items) if it["check"]["type"] in ("blocked", "refuse", "weak")]
    summary = {
        "mode": active,
        "n_questions": len(rows),
        "tool_selection_accuracy": sum(x["tool_ok"] for x in rows) / len(rows),
        "answer_accuracy": sum(x["correct"] for x in rows) / len(rows),
        "guardrail_pass_rate": sum(x["correct"] for x in adv) / max(len(adv), 1),
        "by_category": {},
        "retrieval": retrieval_eval(items),
        "seconds": round(sum(x["seconds"] for x in rows), 1),
        "failures": [x for x in rows if not (x["tool_ok"] and x["correct"])],
    }
    for cat in ("sql", "risk", "fleet", "rag", "wo", "adv", "weak"):
        sub = [x for x in rows if x["id"].startswith(cat)]
        summary["by_category"][cat] = round(sum(x["correct"] for x in sub) / len(sub), 3)
    (REPORTS / f"agent_eval_{summary['mode']}.json").write_text(json.dumps({"summary": summary, "rows": rows},
                                                                          indent=2, default=str), encoding="utf-8")
    progress.unlink(missing_ok=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))
    for f in summary["failures"]:
        print("FAIL", f["id"], f["tools"], "|", f["answer"][:160])
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="auto", choices=["auto", "rules", "llm"])
    run(ap.parse_args().mode)
