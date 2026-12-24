# FactoryPulse - one command per stage. Windows users: run the python commands shown in README.
export PYTHONPATH := src
PY ?= python

.PHONY: setup data warehouse train experiments monitors drift index eval test all api app mcp

setup:        ## install dependencies
	$(PY) -m pip install -r requirements.txt
data:         ## download the 5 raw CSVs
	$(PY) scripts/download_data.py
warehouse:    ## load raw -> DuckDB, check freshness, then dbt build (models + data tests)
	$(PY) -m factorypulse.ingest
	cd dbt_project && dbt source freshness --profiles-dir . && dbt build --profiles-dir .
train:        ## train baselines + LightGBM + XGBoost, log to MLflow
	$(PY) -m factorypulse.train
experiments:  ## ablations, unseen machines, 24-48 h early warning
	$(PY) -m factorypulse.experiments
monitors:     ## CUSUM / SPC / change-point monitors
	$(PY) -m factorypulse.anomaly
drift:        ## Evidently drift report
	$(PY) -m factorypulse.drift
index:        ## chunk + embed manuals into Chroma
	$(PY) -m factorypulse.rag
eval:         ## evaluate the agent (auto = LLM if Ollama is running, else rules)
	$(PY) -m factorypulse.evaluate_agent --mode auto
test:
	$(PY) -m pytest -q
all: data warehouse train experiments monitors drift index eval test
pipeline:     ## same as `all` but orchestrated by Prefect
	$(PY) -m factorypulse.pipeline
api:
	uvicorn factorypulse.api:app --reload --app-dir src
agent-http:   ## agent/MCP tools call the running API over HTTP (start `make api` first)
	FP_API_URL=http://localhost:8000 $(PY) -m factorypulse.agent "Which top 3 machines are most at risk on 2015-11-15?"
app:
	streamlit run app/streamlit_app.py
mcp:
	$(PY) -m factorypulse.mcp_server
mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db
