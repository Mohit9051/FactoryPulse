"""End-to-end MCP test: start the server as a subprocess over stdio, list tools, call two of them."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anyio
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts" / "model.joblib").exists(),
                                reason="needs trained model (run make all)")


async def _session_calls() -> tuple[list[str], dict, dict]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    params = StdioServerParameters(command=sys.executable, args=["-m", "factorypulse.mcp_server"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            names = sorted(t.name for t in (await s.list_tools()).tools)
            ok = await s.call_tool("sql_query", {"sql": "SELECT count(*) AS n FROM dim_machine"})
            bad = await s.call_tool("sql_query", {"sql": "DROP TABLE dim_machine"})
    return names, json.loads(ok.content[0].text), json.loads(bad.content[0].text)


def test_mcp_server_end_to_end():
    names, ok, bad = anyio.run(_session_calls)
    assert names == ["draft_work_order", "fleet_top_risk", "predict_failure", "search_manuals", "sql_query"]
    assert ok["rows"] == [[100]]
    assert bad["blocked"] is True
