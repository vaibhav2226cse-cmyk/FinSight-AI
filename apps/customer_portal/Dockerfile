FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY services/api_gateway/requirements.txt /app/requirements-api.txt
RUN pip install --no-cache-dir -r /app/requirements-api.txt
RUN pip install --no-cache-dir streamlit plotly PyJWT

COPY . /app

ENV PYTHONUNBUFFERED=1
ENV LOCAL_DB_PATH=/app/data/storage/finsight.duckdb

EXPOSE 8502

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8502/_stcore/health')" || exit 1

CMD ["streamlit", "run", "apps/customer_portal/portal.py", "--server.port=8502", "--server.address=0.0.0.0", "--server.headless=true"]
