"""Central configuration: every path and constant lives here, so nothing is hard-coded elsewhere."""
from __future__ import annotations

import os
from pathlib import Path

ROOT: Path = Path(os.getenv("FP_ROOT", Path(__file__).resolve().parents[2]))
DATA_RAW: Path = ROOT / "data" / "raw"
WAREHOUSE: Path = Path(os.getenv("FP_WAREHOUSE", ROOT / "data" / "warehouse.duckdb"))
ARTIFACTS: Path = ROOT / "artifacts"
REPORTS: Path = ROOT / "reports"
MANUALS_DIR: Path = ROOT / "docs" / "manuals"
CHROMA_DIR: Path = ROOT / "data" / "chroma"
DBT_DIR: Path = ROOT / "dbt_project"
MLFLOW_URI: str = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + (ROOT / "mlflow.db").as_posix())

RAW_FILES: dict[str, str] = {
    "telemetry": "PdM_telemetry.csv",
    "errors": "PdM_errors.csv",
    "maint": "PdM_maint.csv",
    "failures": "PdM_failures.csv",
    "machines": "PdM_machines.csv",
}

# Prediction problem
HORIZON_HOURS: int = 24          # predict a failure within the next 24 hours
SAMPLE_EVERY_HOURS: int = 3      # one row per machine every 3 h (reduces near-duplicate rows)

# Leakage-safe, time-based split (no shuffling across time)
TRAIN_END: str = "2015-08-31 23:59:59"
VALID_END: str = "2015-09-30 23:59:59"   # test = Oct 1 .. Dec 31 2015
GAP_HOURS: int = HORIZON_HOURS            # drop rows whose label window crosses a split boundary

SENSORS: tuple[str, ...] = ("volt", "rotate", "pressure", "vibration")
COMPONENTS: tuple[str, ...] = ("comp1", "comp2", "comp3", "comp4")
ERRORS: tuple[str, ...] = ("error1", "error2", "error3", "error4", "error5")

# Tables the agent's SQL tool is allowed to read (everything else is blocked)
SQL_WHITELIST: frozenset[str] = frozenset(
    {"dim_machine", "fact_failures", "fact_errors", "fact_maintenance",
     "fact_telemetry_daily", "predictions"}
)

# If set (e.g. http://localhost:8000), agent + MCP tools call the FastAPI service over HTTP
API_URL: str | None = os.getenv("FP_API_URL")
STALE_AFTER_HOURS: int = 24        # a prediction is flagged stale if its newest data is older than this

OLLAMA_MODEL: str = os.getenv("FP_OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

for _p in (ARTIFACTS, REPORTS, DATA_RAW):
    _p.mkdir(parents=True, exist_ok=True)
