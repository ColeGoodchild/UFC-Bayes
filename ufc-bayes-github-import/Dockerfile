FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    UFC_DATA_DIR=/app/research-data \
    UFC_MODEL_DIR=/state/models \
    UFC_REPORT_DIR=/app/reports \
    UFC_DATABASE_PATH=/state/dashboard.sqlite3
WORKDIR /app
COPY requirements-dashboard.txt ./
RUN python -m pip install --no-cache-dir -r requirements-dashboard.txt \
    && groupadd --gid 10001 dashboard \
    && useradd --uid 10001 --gid dashboard --no-create-home dashboard \
    && mkdir -p /state/data/raw /state/data/processed /state/models /app/reports \
    && chown -R dashboard:dashboard /state
COPY src/ ./src/
COPY data/processed/fighters.parquet data/processed/fighter_attributes.parquet data/processed/fights.parquet /app/research-data/processed/
COPY data/notebook/audited_fights.parquet /app/research-data/notebook/
COPY data/notebook/detailed_rounds/fight_history_full.parquet /app/research-data/notebook/detailed_rounds/
COPY data/external/dashboard_fighter_context.json data/external/career_profiles.json data/external/dwcs_prospects.json /app/research-data/external/
RUN mkdir -p /app/research-data/raw
COPY reports/data_integrity_alert.json reports/audit_revalidation_latest.json reports/dashboard_refresh_status.json reports/dashboard_main.json reports/dashboard_comparison_latest.json ./reports/
COPY reports/audit_revalidation/ ./reports/audit_revalidation/
COPY reports/prospective/ ./reports/prospective/
COPY reports/symmetric_summary.json reports/final_holdout.json reports/calibration_summary.csv ./reports/
COPY reports/fight_insights/ ./reports/fight_insights/
COPY reports/paper_evaluation/ ./reports/paper_evaluation/
COPY reports/fight_day/ ./reports/fight_day/
COPY reports/price_reviews/ ./reports/price_reviews/
COPY scripts/smoke_dashboard.py scripts/manage_database.py ./scripts/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "scripts/smoke_dashboard.py", "--health-only"]
CMD ["python", "-m", "uvicorn", "ufc_predictor.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
