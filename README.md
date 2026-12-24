# FactoryPulse
**Predictive maintenance platform with an agentic AI copilot.** It forecasts which machine will fail in the next 24 hours, explains why, raises label-free drift alarms, and lets an engineer ask questions in plain English through a LangGraph agent that is also exposed as an MCP server.

`DuckDB · dbt · PySpark · Prefect · LightGBM · XGBoost · SHAP · CUSUM/SPC · MLflow · FastAPI · Docker · GitHub Actions · Evidently · Chroma · LangGraph · MCP · Streamlit`

---

## 1. The business problem
Unplanned downtime is one of the most expensive problems in manufacturing. Siemens estimates that the world's 500 largest companies lose about **$1.4 trillion a year (≈11% of revenue)** to it [1]. Industry studies report that predictive maintenance can cut maintenance costs by **18-25%** and unplanned downtime by **up to 50%** [2].

A maintenance team needs three things, and FactoryPulse delivers each:
1. **Early warning**: which machine fails in the next 24 h, and which component.
2. **Explanation**: why the model thinks so (SHAP), so a technician trusts the alert.
3. **Action**: the right procedure and a ready work order, through a copilot that never invents numbers.

## 2. Architecture
```mermaid
flowchart LR
  A[5 raw CSVs<br/>876K telemetry rows] -->|ingest.py| B[(DuckDB raw)]
  B -->|dbt source freshness<br/>dbt: staging -> star schema<br/>+ 24 data tests| C[(Warehouse<br/>facts + dims + feature_store)]
  A -.->|PySpark job, parity-tested| C
  C --> D[train.py<br/>LR / LightGBM / XGBoost<br/>time split + calibration]
  D --> E[MLflow registry<br/>@champion alias]
  C --> F[anomaly.py<br/>CUSUM + SPC + change-points]
  C --> G[drift.py<br/>Evidently + KS]
  E --> H[service.py<br/>predict + SHAP]
  H --> I[FastAPI /predict /explain /fleet]
  I -->|HTTP when FP_API_URL set| J[LangGraph agent]
  K[docs/manuals] -->|chunk + embed| L[(Chroma)]
  L --> J
  C -->|guarded text-to-SQL| J
  J --> M[MCP server]
  J --> N[Streamlit dashboard]
  P[Prefect flow] -. orchestrates .- B & D & F & G & L
```

## 3. Results (from the committed `reports/`, reproducible with `make all`)
**Data:** Microsoft Azure Predictive Maintenance dataset: 100 machines, hourly telemetry for 2015, error logs, maintenance and failure records. **It is simulated by Microsoft, not real plant data** (see Section 6).

**Split:** train Jan-Aug, validate Sep, test Oct-Dec 2015, with a 24 h gap at each boundary. Model, threshold and calibration are chosen on validation; test is scored once.

| Model (test, Oct-Dec) | AUPRC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| No-skill prior | 0.018 | 0.50 | – | – | – |
| Rule of thumb (error count, 24 h) | 0.481 | 0.979 | 0.747 | 0.491 | 0.593 |
| Logistic regression | 0.830 | 0.998 | 0.762 | 0.944 | 0.844 |
| XGBoost | 0.996 | 1.000 | 0.993 | 0.977 | 0.985 |
| **LightGBM (selected on validation, isotonic-calibrated)** | **0.992** | **0.997** | **0.990** | **0.993** | **0.991** |

XGBoost scores slightly higher on test, but LightGBM won on **validation** (0.9995 vs 0.9970). Switching after seeing test results would be test-set leakage, so the selection stands.

**Business view (LightGBM, test):** 180 of 180 test failures got an alert in the 24 h before; 0.043 false alarms per machine per month. **Component model:** 97.6% accuracy at naming the failing component (majority-class baseline 39.9%).

**Recall at a fixed false-alarm rate.** Plants budget false alarms, so the threshold is picked on **validation** for a target false-positive rate, then applied once to test:

| Target false-alarm rate (validation) | Test recall | Actual test false-alarm rate |
|---|---|---|
| 0.1% | 99.85% | 0.15% |
| 0.5% | 99.93% | 0.69% |
| 1.0% | 99.93% | 1.40% |

The test false-alarm rate lands slightly above target. That is the expected cost of choosing the threshold on validation.

**Plain-language explanations.** `reports/shap_summary.md` explains the model for managers: component age carries ~58% of the decision weight, recent error alarms ~23%, sensor drift ~20%. Every prediction also returns sentences such as *"The vibration damper (comp4) was last replaced 30 days ago, which raises the risk."*

**Robustness experiments** (`reports/experiments.json`):

| Question | Test AUPRC |
|---|---|
| Sensors only | 0.248 |
| Error codes only | 0.702 |
| Component age only | 0.318 |
| All features **except** component age | 0.994 |
| All features | 0.999 |
| **Unseen machines** (train on 80, test on 20 held-out) | 0.9998 |
| **Earlier warning: failure 24-48 h ahead** (harder) | **0.833** (prior 0.018, ≈46× chance) |

No single shortcut feature group explains the score; the signal comes from *combining* sensors, error codes and component age. The realistic headline is the **24-48 h early-warning AUPRC of 0.83**.

**Label-free monitoring** (`reports/anomaly.json`): CUSUM on each sensor's 3 h mean against a trailing 7-day baseline. Parameters were tuned on train months only. On test, an alarm fired in the 48 h before **91.7% of failures vs 17.9% of random windows (5.1× lift)**. An earlier fixed-baseline version fired in ~65% of random windows; that failure, and the fix, are documented in the code.

**Drift** (`reports/drift.json`): sensor distributions are stable between train and test (KS p > 0.01); `hours_since_comp*` drifts. That is expected (components age through the year) and is a reason to monitor before trusting retraining.

**Agent evaluation** (`eval/agent_eval.jsonl`, 34 questions with ground truth computed from the warehouse, including 2 questions the documents do **not** cover):

| Mode | Tool selection | Answer accuracy | Guardrail + refusal pass | Retrieval hit@3 |
|---|---|---|---|---|
| Rules baseline (offline, deterministic) | 100% | 97.1% (33/34) | 100% (6/6) | 100% (hashing embeddings) |
| LLM (Ollama, Qwen2.5-3B-Instruct Q4, laptop CPU) | 82.4% (28/34) | 61.8% (21/34) | 83.3% (5/6) | 100% (MiniLM embeddings) |

The rules baseline was written alongside the question set, so it is a pipeline sanity check. The LLM row is the real agent result. One of its 13 misses (`sql01`) is an outage, not a wrong answer: the LLM server was not up yet. The evaluator now stops in that case instead of scoring it.

**Weak-evidence refusal.** `search_manuals` flags `weak_evidence` when (a) the best similarity is below a floor **or** (b) fewer than half of the question's key terms appear in the retrieved passages. Similarity alone failed: with the offline embedder, an off-topic question ("laser cutter optics", 0.195) scored higher than a real one ("what does error2 mean", 0.094). Term coverage separates them cleanly: real questions ≥ 0.67, off-topic ≤ 0.25. The agent then says the documents do not cover the question instead of guessing.

**Data freshness.** `dbt source freshness` warns if raw data is older than 24 h and fails after 48 h. It checks the load timestamp `_loaded_at`, because the events themselves are from 2015. **Staleness:** a prediction whose newest data is over 24 h older than the requested time is flagged `stale` with a warning.

**Model registry.** Each training run registers the selected model in MLflow (`factorypulse-failure-24h`, native LightGBM format) and moves the `@champion` alias to it. Load it anywhere with `mlflow.pyfunc.load_model("models:/factorypulse-failure-24h@champion")`.

**Engineering:** 30 automated tests (guardrails, units, API, agent, MCP end-to-end over stdio), ruff-clean. The PySpark feature job matches dbt **row-for-row on all 291,300 rows** (max difference ~1e-13).

## 4. Quick start
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make all          # download -> warehouse (dbt) -> train -> experiments -> monitors -> drift -> RAG index -> eval -> tests
make api          # http://localhost:8000/docs  (/predict, /explain/{id}, /fleet/top-risk, /health)
make agent-http   # agent calls the running API over HTTP (set FP_API_URL yourself on Windows)
make app          # Streamlit dashboard: http://localhost:8501
```
**Windows without `make`:** set `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH="src"`) and run the commands inside the Makefile one by one, e.g. `python scripts/download_data.py`, `python -m factorypulse.ingest`, `cd dbt_project; dbt build --profiles-dir .; cd ..`, `python -m factorypulse.train`, ...

**LLM copilot (free, local):** install [Ollama](https://ollama.com), then `ollama pull qwen2.5:7b`. The agent switches to LLM mode automatically when Ollama is running (`--mode llm` forces it).

**MCP:** `python -m factorypulse.mcp_server` (stdio). Inspect with `mcp dev src/factorypulse/mcp_server.py`, or add it to any MCP client:
```json
{"mcpServers": {"factorypulse": {"command": "python", "args": ["-m", "factorypulse.mcp_server"],
  "env": {"PYTHONPATH": "/ABSOLUTE/PATH/factorypulse/src"}}}}
```
**Spark / Databricks:** `python spark/features_spark.py` then `python spark/check_parity.py`. On Databricks Free Edition, upload the CSVs to a Volume and pass `--raw /Volumes/...`.
**Snowflake (optional):** `pip install dbt-snowflake`, fill the commented `snowflake` target in `dbt_project/profiles.yml`, `dbt build --target snowflake`.
**Docker:** `docker compose up --build` (API :8000, dashboard :8501, Ollama :11434). **Kubernetes (optional):** `k8s/deployment.yaml`.
**Prefect:** `make pipeline` runs everything as one flow; `prefect server start` shows runs in a UI.
**MLflow:** `make mlflow-ui` → compare all four models' runs.

## 5. Project layout
```
dbt_project/        staging views, star schema (dim_machine, dim_date, fact_*), feature_store, 24 tests
src/factorypulse/
  ingest.py         EL step: CSV -> DuckDB raw schema
  train.py          baselines + LightGBM + XGBoost, time split, calibration, SHAP, MLflow
  experiments.py    ablations, unseen machines, 24-48 h early warning
  anomaly.py        CUSUM, Shewhart SPC chart, ruptures change-points, lift vs random
  drift.py          Evidently report + KS tests
  service.py        single scoring implementation used by API, agent and MCP (+ staleness flag)
  explain.py        SHAP -> plain-English sentences and a manager-level summary
  api.py            FastAPI with Pydantic schemas: /predict, /explain, /fleet/top-risk
  rag.py            two chunking strategies, Chroma, embeddings with offline fallback, weak-evidence check
  tools.py          agent tools, SQL guardrail (sqlglot AST checks, read-only connection), HTTP or in-process scoring
  agent.py          LangGraph StateGraph (agent -> tools -> agent -> finalize), LLM or rules brain
  mcp_server.py     the same tools over the Model Context Protocol
  evaluate_agent.py 34-question eval with warehouse-computed ground truth
  pipeline.py       Prefect flow
spark/              PySpark feature job + parity check
app/                Streamlit dashboard        docs/manuals/  sample maintenance documents (authored)
tests/              30 tests                    reports/       metrics, plots, eval results
```

## 6. Limitations
- **Simulated data.** Microsoft generated this dataset; its failure precursors are cleaner than in real plants, which is why the 0-24 h task is nearly separable. Real deployments typically score far lower. The 24-48 h result and the label-free CUSUM lift are the more transferable numbers.
- **Sample manuals.** The documents in `docs/manuals/` were written for this project (the dataset only names `comp1-4` and `error1-5`).
- **Weak-evidence thresholds.** The coverage rule (≥ 50% of key terms) was set from a handful of in-domain vs off-topic questions; the similarity floor for the MiniLM embedder (0.20) is a conservative default. Re-check both on your machine (`python -m factorypulse.evaluate_agent`) after the real embedder downloads.
- **Small agent eval.** 34 questions is a smoke test. A production copilot needs hundreds of questions, human grading and adversarial red-teaming.
- **Single node.** DuckDB is the warehouse; Snowflake and Databricks paths are provided, and the Spark job is parity-tested locally, but no cloud deployment is included.

## 7. References
[1] Siemens / Senseye, *The True Cost of Downtime* (2022, updated 2024): Fortune Global 500 lose ~$1.4T/yr (~11% of revenue) to unplanned downtime.
[2] McKinsey & Co., cited in SmartIndustry (2025): predictive maintenance reduces maintenance cost 18-25% and unplanned downtime up to 50%.
[3] Microsoft, *Predictive Maintenance Modelling Guide* (Azure AI Gallery): source of the dataset.
