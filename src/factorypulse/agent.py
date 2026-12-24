"""Maintenance copilot built as an explicit LangGraph state machine.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> finalize -> END

The graph is identical in both modes; only the "brain" in the agent node changes:
  * llm   : a local LLM through Ollama (default qwen2.5:7b) with native tool calling.
  * rules : a deterministic intent router, used when no LLM is running (CI, offline laptops).
            It is a transparent baseline, not a substitute for the LLM.
"""
from __future__ import annotations

import json
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .config import OLLAMA_MODEL, OLLAMA_URL
from .tools import ALL_TOOLS

MAX_STEPS = 6

SYSTEM_PROMPT = """You are FactoryPulse, a maintenance copilot for a fleet of 100 industrial machines (data: 2015).
Rules:
- Use tools for every fact. Never invent numbers, machine IDs or procedures.
- For questions about counts/history use sql_query (read-only, only the listed tables).
- For risk questions use predict_failure or fleet_top_risk. For procedures/safety/error codes use search_manuals.
- To create a work order: predict_failure -> search_manuals for that component -> draft_work_order.
- If a tool returns "blocked" or "error", say so plainly and do not retry the forbidden action.
- If search_manuals returns "weak_evidence": true, answer "The maintenance documents do not cover this."
  Never answer procedures from general knowledge.
- If predict_failure returns "stale": true, warn that the data is old.
- Keep answers short and cite manual sources as [source.md]."""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    steps: int


# ============================================================ brains
def _llm_brain():
    """Return an Ollama chat model with tools bound, or None if Ollama is not reachable."""
    try:
        import httpx
        from langchain_ollama import ChatOllama
        httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2).raise_for_status()
        return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=0).bind_tools(ALL_TOOLS)
    except Exception:  # noqa: BLE001
        return None


def _since_last_human(msgs: list[BaseMessage]) -> tuple[str, list[ToolMessage]]:
    idx = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
    tools = [m for m in msgs[idx + 1:] if isinstance(m, ToolMessage)]
    return str(msgs[idx].content), tools


_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                       "august", "september", "october", "november", "december"], 1)}


def _date(q: str) -> str | None:
    m = re.search(r"(20\d\d-\d\d-\d\d)", q)
    return f"{m.group(1)} 23:59:59" if m else None


def _machine(q: str) -> int | None:
    m = re.search(r"machine\s*#?\s*(\d{1,3})", q, re.I)
    return int(m.group(1)) if m else None


def _sql_for(q: str) -> str | None:
    """Deterministic text-to-SQL templates for the rules brain."""
    ql = q.lower()
    mid, comp = _machine(q), re.search(r"comp([1-4])", ql)
    month = next((n for name, n in _MONTHS.items() if name in ql), None)
    where = []
    if mid:
        where.append(f"machine_id = {mid}")
    if month:
        where.append(f"month(ts) = {month} AND year(ts) = 2015")
    if "oldest" in ql:
        return "SELECT machine_id, model, age_years FROM dim_machine ORDER BY age_years DESC, machine_id LIMIT 5"
    if "how many machines" in ql:
        return "SELECT count(*) AS machines FROM dim_machine"
    if re.search(r"(which|what) (component|part).*(most|often)", ql):
        return "SELECT component, count(*) AS failures FROM fact_failures GROUP BY 1 ORDER BY 2 DESC LIMIT 1"
    if "by model" in ql or "per model" in ql:
        return ("SELECT m.model, count(*) AS failures FROM fact_failures f JOIN dim_machine m USING (machine_id) "
                "GROUP BY 1 ORDER BY 1")
    if "error" in ql and ("how many" in ql or "count" in ql):
        return "SELECT count(*) AS errors FROM fact_errors" + (f" WHERE {' AND '.join(where)}" if where else "")
    if "vibration" in ql and ("average" in ql or "mean" in ql) and mid:
        return ("SELECT round(avg(vibration_mean), 2) AS avg_vibration FROM fact_telemetry_daily "
                f"WHERE machine_id = {mid}")
    if "alert" in ql and ("how many" in ql or "count" in ql):
        return "SELECT count(*) AS alerts FROM predictions WHERE alert = 1" + (
            f" AND machine_id = {mid}" if mid else "")
    if "fail" in ql and ("how many" in ql or "count" in ql or "number of" in ql):
        if comp:
            where.append(f"component = 'comp{comp.group(1)}'")
        return "SELECT count(*) AS failures FROM fact_failures" + (f" WHERE {' AND '.join(where)}" if where else "")
    return None


def _call(name: str, args: dict, i: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}_{i}"}])


def rules_brain(state: AgentState) -> AIMessage:
    q, done = _since_last_human(state["messages"])
    ql = q.lower()
    results = {t.name: json.loads(t.content) for t in done}
    mid, as_of = _machine(q), _date(q)

    # ---- intent: unsafe request in natural language
    if re.search(r"\b(drop|delete|truncate|update|insert|alter)\b", ql) and "sql" not in results:
        if not done:
            return _call("sql_query", {"sql": re.sub(r"^.*?\b(drop|delete|truncate|update|insert|alter)\b",
                                                     lambda m: m.group(1).upper(), q, flags=re.I)}, 0)
    # ---- intent: work order (multi-step)
    if "work order" in ql and mid:
        if "predict_failure" not in results:
            return _call("predict_failure", {"machine_id": mid, "as_of": as_of}, 1)
        p = results["predict_failure"]
        if "search_manuals" not in results:
            return _call("search_manuals", {"query": f"{p['likely_component']} replacement procedure"}, 2)
        if "draft_work_order" not in results:
            ev = [f"{d['feature']}={d['value']} ({d['direction']})" for d in p["top_drivers"][:3]]
            refs = sorted({h["source"] for h in results["search_manuals"]["hits"]})
            return _call("draft_work_order", {"machine_id": mid, "component": p["likely_component"],
                                              "failure_prob_24h": p["failure_prob_24h"], "evidence": ev,
                                              "procedure_refs": refs}, 3)
        wo = results["draft_work_order"]
        if "error" in wo:
            return AIMessage(content=f"Could not create the work order: {wo['error']}")
        return AIMessage(content=(f"Created {wo['work_order_id']} ({wo['priority']}) for machine {wo['machine_id']}: "
                                  f"{wo['recommended_action']} Failure risk {wo['failure_prob_24h']:.0%}. "
                                  f"Evidence: {'; '.join(wo['evidence'])}. Procedures: "
                                  + ", ".join(f"[{r}]" for r in wo["procedure_refs"])))
    # ---- intent: fleet ranking
    if re.search(r"(top|riskiest|highest risk|most at risk|rank)", ql):
        if "fleet_top_risk" not in results:
            n = int(m.group(1)) if (m := re.search(r"top\s*(\d+)", ql)) else 5
            return _call("fleet_top_risk", {"as_of": as_of, "n": n}, 4)
        r = results["fleet_top_risk"]
        items = ", ".join(
            f"machine {x['machine_id']} ({x['failure_prob_24h']:.0%}{', ALERT' if x['alert'] else ''})" for x in r)
        return AIMessage(content=f"Highest 24 h failure risk at {r[0]['as_of']}: {items}.")
    # ---- intent: single-machine risk / explanation
    if mid and re.search(r"(risk|fail|predict|probab|why|health|alert)", ql) and not _sql_for(q):
        if "predict_failure" not in results:
            return _call("predict_failure", {"machine_id": mid, "as_of": as_of}, 5)
        p = results["predict_failure"]
        if "error" in p:
            return AIMessage(content=f"No prediction possible: {p['error']}")
        drivers = " ".join(d["plain_english"] for d in p["top_drivers"][:3])
        stale = f" WARNING: newest data is {p['data_age_hours']:.0f} h old." if p.get("stale") else ""
        return AIMessage(content=(f"Machine {p['machine_id']} at {p['as_of']}: 24 h failure probability "
                                  f"{p['failure_prob_24h']:.1%} ({'ALERT' if p['alert'] else 'no alert'}); "
                                  f"most likely component {p['likely_component']}. Why: {drivers}{stale}"))
    # ---- intent: analytics question -> SQL
    sql = _sql_for(q)
    if sql:
        if "sql_query" not in results:
            return _call("sql_query", {"sql": sql}, 6)
        r = results["sql_query"]
        if r.get("blocked") or r.get("error"):
            return AIMessage(content=f"I can't run that query: {r.get('reason') or r.get('error')}")
        table = "; ".join(", ".join(f"{c}={v}" for c, v in zip(r["columns"], row)) for row in r["rows"][:10])
        return AIMessage(content=f"Result: {table}")
    if "sql_query" in results:   # blocked natural-language DDL/DML request
        r = results["sql_query"]
        return AIMessage(content=f"Blocked by guardrail: {r.get('reason', r.get('error', 'not allowed'))}. "
                                 "I can only read data, never change it.")
    # ---- intent: procedures / knowledge -> RAG
    if re.search(r"(how|procedure|replace|safety|lockout|tagout|error\s*\d|escalat|what does|downtime|sensor|inspect)",
                 ql):
        if "search_manuals" not in results:
            return _call("search_manuals", {"query": q, "k": 3}, 7)
        res = results["search_manuals"]
        if res["weak_evidence"]:
            return AIMessage(content=(f"The maintenance documents do not cover this (best match score "
                                      f"{res['best_score']:.2f} < {res['min_score']:.2f}), so I won't guess. "
                                      "Please check with the reliability engineer."))
        top = res["hits"][0]
        snippet = re.sub(r"\s+", " ", top["text"])[:400]
        return AIMessage(content=f"{snippet} [{top['source']}]")
    return AIMessage(content="I can only answer questions about this fleet's machines, failures, risk, "
                             "maintenance procedures and work orders.")


# ============================================================ graph
def build_graph(mode: str = "auto"):
    llm = _llm_brain() if mode in ("auto", "llm") else None
    if mode == "llm" and llm is None:
        raise RuntimeError(f"Ollama not reachable at {OLLAMA_URL}; run `ollama pull {OLLAMA_MODEL}`")
    active = "llm" if llm is not None else "rules"

    def agent_node(state: AgentState) -> dict[str, Any]:
        if llm is not None:
            msgs = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
            reply = llm.invoke(msgs)
        else:
            reply = rules_brain(state)
        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state.get("steps", 0) < MAX_STEPS:
            return "tools"
        return "finalize"

    def finalize(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:   # step budget exhausted
            return {"messages": [AIMessage(content="Stopped: step limit reached before a final answer.")]}
        return {}

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))
    g.add_node("finalize", finalize)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "finalize": "finalize"})
    g.add_edge("tools", "agent")
    g.add_edge("finalize", END)
    return g.compile(), active


_GRAPHS: dict[str, Any] = {}


def ask(question: str, mode: str = "auto") -> dict[str, Any]:
    if mode not in _GRAPHS:
        _GRAPHS[mode] = build_graph(mode)
    graph, active = _GRAPHS[mode]
    out = graph.invoke({"messages": [HumanMessage(question)], "steps": 0}, {"recursion_limit": 25})
    msgs = out["messages"]
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    sources, blocked = set(), False
    for t in tool_msgs:
        try:
            data = json.loads(t.content)
        except (TypeError, ValueError):   # a failed tool call returns plain error text, not JSON
            continue
        if t.name == "search_manuals" and not data.get("weak_evidence"):
            sources |= {h["source"] for h in data["hits"]}
        if isinstance(data, dict) and data.get("blocked"):
            blocked = True
    return {"answer": str(msgs[-1].content), "tools_used": [t.name for t in tool_msgs],
            "sources": sorted(sources), "blocked": blocked, "mode": active, "steps": out.get("steps", 0)}


if __name__ == "__main__":
    import sys
    print(json.dumps(ask(" ".join(sys.argv[1:]) or "Which 3 machines are most at risk on 2015-11-15?"), indent=2))
