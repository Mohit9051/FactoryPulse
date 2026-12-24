FROM python:3.11-slim
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build the warehouse, model and index at image build time so the container starts ready
RUN python scripts/download_data.py && python -m factorypulse.ingest \
    && cd dbt_project && dbt build --profiles-dir . && cd .. \
    && python -m factorypulse.train && python -m factorypulse.rag
EXPOSE 8000 8501
CMD ["uvicorn", "factorypulse.api:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "src"]
