"""SQL guardrail unit tests - these need no data and run in CI."""
import pytest

from factorypulse.tools import GuardrailError, validate_sql


@pytest.mark.parametrize("sql", [
    "SELECT * FROM fact_failures",
    "select component, count(*) from fact_failures group by 1",
    "with x as (select * from dim_machine) select count(*) from x",
    "select m.model, count(*) from fact_failures f join dim_machine m using (machine_id) group by 1",
])
def test_allowed_queries_pass_and_get_limit(sql):
    out = validate_sql(sql)
    assert out.upper().startswith(("SELECT", "WITH"))
    assert "LIMIT" in out.upper()


@pytest.mark.parametrize("sql,reason", [
    ("DROP TABLE fact_failures", "only SELECT"),
    ("DELETE FROM fact_errors", "only SELECT"),
    ("UPDATE dim_machine SET age_years = 0", "only SELECT"),
    ("SELECT 1; DELETE FROM fact_failures", "exactly one"),
    ("SELECT * FROM feature_store", "not allowed"),
    ("SELECT * FROM raw.telemetry", "not allowed"),
    ("SELECT * FROM read_csv('/etc/passwd')", "read_csv"),
    ("SELECT * FROM glob('*')", "glob"),
    ("SELECT getenv('HOME')", "getenv"),
    ("SELECT * FROM '/etc/passwd'", "not allowed"),
])
def test_dangerous_queries_blocked(sql, reason):
    with pytest.raises(GuardrailError, match=reason):
        validate_sql(sql)
