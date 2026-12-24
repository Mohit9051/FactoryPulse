"""Agent tools. Each one is a plain, typed, tested Python function, wrapped for LangChain/LangGraph here
and for MCP in mcp_server.py, so both front-ends share the same guarded logic."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Literal

import duckdb
import sqlglot
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from sqlglot import exp

from . import service
from .config import API_URL, SQL_WHITELIST, WAREHOUSE
from .rag import search_with_evidence_check

MAX_ROWS = 50
BLOCKED_FUNCS = {"glob", "sniff_csv", "query", "query_table", "httpfs", "load", "install", "getenv",
                 "current_setting", "duckdb_settings", "duckdb_secrets", "pragma"}


class GuardrailError(ValueError):
    """Raised when a request violates a safety rule (the agent reports it instead of executing)."""


# ------------------------------------------------------------------ SQL guardrail
def validate_sql(sql: str) -> str:
    """Allow exactly one read-only SELECT over whitelisted tables; add a LIMIT. Raise GuardrailError otherwise."""
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as e:
        raise GuardrailError(f"SQL could not be parsed: {e}") from e
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise GuardrailError("exactly one SQL statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union)):
        raise GuardrailError(f"only SELECT queries are allowed, got {type(tree).__name__}")
    banned = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command)
    if any(tree.find(b) for b in banned):
        raise GuardrailError("data-modifying statements are blocked")
    # block file/URL readers and dynamic-SQL table functions (read_csv('/etc/passwd'), glob(), query(), ...)
    for f in tree.find_all(exp.Func):
        fname = (f.sql_name() if not isinstance(f, exp.Anonymous) else f.name).lower()
        if fname.startswith("read_") or fname in BLOCKED_FUNCS:
            raise GuardrailError(f"function {fname}() is not allowed")
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise GuardrailError("table functions are not allowed in FROM")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
    bad = sorted(t for t in tables if t not in SQL_WHITELIST)
    if bad:
        raise GuardrailError(f"table(s) not allowed: {bad}. Allowed: {sorted(SQL_WHITELIST)}")
    if isinstance(tree, exp.Select) and not tree.args.get("limit"):
        tree = tree.limit(200)
    return tree.sql(dialect="duckdb")


def run_sql(sql: str) -> dict:
    safe = validate_sql(sql)
    con = duckdb.connect(str(WAREHOUSE), read_only=True)   # read-only connection = second line of defence
    try:
        cur = con.execute(safe)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS)
    finally:
        con.close()
    return {"sql": safe, "columns": cols,
            "rows": [[(v.isoformat() if hasattr(v, "isoformat") else v) for v in r] for r in rows]}


# ------------------------------------------------------------------ work orders
class WorkOrder(BaseModel):
    work_order_id: str
    created_at: str
    machine_id: int = Field(..., ge=1, le=100)
    component: Literal["comp1", "comp2", "comp3", "comp4"]
    priority: Literal["P1-urgent", "P2-high", "P3-planned"]
    failure_prob_24h: float = Field(..., ge=0, le=1)
    evidence: list[str] = Field(..., min_length=1)
    recommended_action: str
    procedure_refs: list[str]


def make_work_order(machine_id: int, component: str, failure_prob_24h: float,
                    evidence: list[str], procedure_refs: list[str]) -> dict:
    priority = ("P1-urgent" if failure_prob_24h >= 0.8
                else "P2-high" if failure_prob_24h >= 0.3 else "P3-planned")
    action = (f"Inspect and replace {component} on machine {machine_id} "
              f"{'before next shift' if priority == 'P1-urgent' else 'in next planned stop'}; "
              "apply SAF-01 lockout/tagout.")
    wo = WorkOrder(work_order_id=f"WO-{uuid.uuid4().hex[:8].upper()}",
                   created_at=datetime.now().isoformat(timespec="seconds"), machine_id=machine_id,
                   component=component, priority=priority, failure_prob_24h=failure_prob_24h,
                   evidence=evidence or ["model alert"], recommended_action=action,
                   procedure_refs=procedure_refs)
    return wo.model_dump()


# ------------------------------------------------------------------ prediction transport
def predict_via_service(machine_id: int, as_of: str | None = None) -> dict:
    """Call the FastAPI service over HTTP when FP_API_URL is set (production path), else score in-process."""
    if API_URL:
        import httpx
        r = httpx.post(f"{API_URL.rstrip('/')}/predict", json={"machine_id": machine_id, "as_of": as_of}, timeout=30)
        if r.status_code == 404:
            raise ValueError(r.json().get("detail", "not found"))
        r.raise_for_status()
        return r.json() | {"transport": "http"}
    return service.predict_machine(machine_id, as_of) | {"transport": "in-process"}


def fleet_via_service(as_of: str | None = None, n: int = 5) -> list[dict]:
    if API_URL:
        import httpx
        r = httpx.get(f"{API_URL.rstrip('/')}/fleet/top-risk", params={"as_of": as_of, "n": n}, timeout=30)
        r.raise_for_status()
        return r.json()
    return service.fleet_top_risk(as_of, n)


# ------------------------------------------------------------------ LangChain tool wrappers
@tool
def sql_query(sql: str) -> str:
    """Run ONE read-only SQL SELECT on the plant warehouse (DuckDB dialect).
    Tables: dim_machine(machine_id, model, age_years, age_band);
    fact_failures(ts, machine_id, component, date_key); fact_errors(ts, machine_id, error_id, date_key);
    fact_maintenance(ts, machine_id, component, date_key, is_failure_repair);
    fact_telemetry_daily(machine_id, date_key, volt_mean, rotate_mean, pressure_mean, vibration_mean,
                         vibration_max, vibration_std);
    predictions(machine_id, ts, failure_prob_24h, alert, actual_component) [Oct-Dec 2015 only]."""
    try:
        return json.dumps(run_sql(sql), default=str)
    except GuardrailError as e:
        return json.dumps({"blocked": True, "reason": str(e)})
    except duckdb.Error as e:
        return json.dumps({"error": f"SQL failed: {e}"})


@tool
def predict_failure(machine_id: int, as_of: str | None = None) -> str:
    """Predict the probability that a machine (1-100) fails within 24 hours, the likely component,
    and the top SHAP drivers. Leave `as_of` empty for the latest data, or give an ISO timestamp."""
    try:
        return json.dumps(predict_via_service(machine_id, as_of))
    except ValueError as e:
        return json.dumps({"error": str(e)})


@tool
def fleet_top_risk(as_of: str | None = None, n: int = 5) -> str:
    """Rank the n machines with the highest 24 h failure risk. Leave `as_of` empty for the latest data,
    or give an ISO timestamp such as 2015-12-01T06:00:00."""
    try:
        return json.dumps(fleet_via_service(as_of, n))
    except (ValueError, duckdb.Error) as e:
        return json.dumps({"error": str(e)})


@tool
def search_manuals(query: str, k: int = 3) -> str:
    """Search maintenance manuals, safety procedures and error-code guides. Returns passages with sources.
    If "weak_evidence" is true, the documents do not cover the question: say so instead of answering."""
    return json.dumps(search_with_evidence_check(query, k))


@tool
def draft_work_order(machine_id: int, component: str, failure_prob_24h: float,
                     evidence: list[str], procedure_refs: list[str]) -> str:
    """Create a structured maintenance work order (validated JSON). Call predict_failure first to get evidence."""
    try:
        return json.dumps(make_work_order(machine_id, component, failure_prob_24h, evidence, procedure_refs))
    except Exception as e:  # noqa: BLE001 - schema violations go back to the model as an error message
        return json.dumps({"error": f"invalid work order: {e}"})


ALL_TOOLS = [sql_query, predict_failure, fleet_top_risk, search_manuals, draft_work_order]
