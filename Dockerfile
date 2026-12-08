FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
  && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY config ./config
COPY scripts ./scripts
COPY data/documents ./data/documents

RUN pip install --no-cache-dir -r requirements.txt

ENV PYTHONPATH=/app
ENV CHROMA_PATH=/app/data/chroma
ENV DOCUMENTS_PATH=/app/data/documents
ENV API_KEYS_PATH=/app/config/api_keys.yaml
ENV AUDIT_LOG_PATH=/app/data/audit.log.jsonl

COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/docker-entrypoint.sh"]
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]