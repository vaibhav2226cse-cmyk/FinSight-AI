FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY services/api_gateway/requirements.txt /app/requirements-api.txt
RUN pip install --no-cache-dir -r /app/requirements-api.txt
RUN pip install --no-cache-dir streamlit plotly

COPY . /app

ENV PYTHONUNBUFFERED=1
ENV LOCAL_DB_PATH=/app/data/storage/finsight.duckdb

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "apps/internal_command_center/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
