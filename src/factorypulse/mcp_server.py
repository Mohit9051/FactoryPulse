"""Model Context Protocol (MCP) server: exposes the same guarded tools to any MCP client
(IDEs, desktop assistants, MCP Inspector ...).

Run (stdio):  python -m factorypulse.mcp_server
Inspect:      mcp dev src/factorypulse/mcp_server.py
"""
from __future__ import annotations

from typing import Any

try:                                   # MCP Python SDK v2
    from mcp.server import MCPServer as _Server
except ImportError:                    # MCP Python SDK v1
    from mcp.server.fastmcp import FastMCP as _Server

from .rag import search_with_evidence_check
from .tools import GuardrailError, fleet_via_service, make_work_order, predict_via_service, run_sql

mcp = _Server("factorypulse")


@mcp.tool()
def sql_query(sql: str) -> dict[str, Any]:
    """Run ONE read-only SELECT on the plant warehouse (tables: dim_machine, fact_failures, fact_errors,
    fact_maintenance, fact_telemetry_daily, predictions). Writes and file access are blocked."""
    try:
        return run_sql(sql)
    except GuardrailError as e:
        return {"blocked": True, "reason": str(e)}


@mcp.tool()
def predict_failure(machine_id: int, as_of: str | None = None) -> dict[str, Any]:
    """24-hour failure probability, likely component and top SHAP drivers for machine 1-100."""
    return predict_via_service(machine_id, as_of)


@mcp.tool()
def fleet_top_risk(as_of: str | None = None, n: int = 5) -> list[dict[str, Any]]:
    """The n machines with the highest 24-hour failure risk at time as_of."""
    return fleet_via_service(as_of, n)


@mcp.tool()
def search_manuals(query: str, k: int = 3) -> dict[str, Any]:
    """Search maintenance manuals, safety procedures and error-code guides (with sources).
    weak_evidence=true means the documents do not cover the question."""
    return search_with_evidence_check(query, k)


@mcp.tool()
def draft_work_order(machine_id: int, component: str, failure_prob_24h: float,
                     evidence: list[str], procedure_refs: list[str]) -> dict[str, Any]:
    """Create a schema-validated maintenance work order."""
    return make_work_order(machine_id, component, failure_prob_24h, evidence, procedure_refs)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
