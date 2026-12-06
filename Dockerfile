FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PDM_CHECK_UPDATE=false \
    HF_HOME=/app/.cache/huggingface
WORKDIR /app

RUN pip install --no-cache-dir pdm

COPY pyproject.toml pdm.lock README.md ./
COPY src ./src
RUN pdm install --prod --frozen-lockfile --no-editable

ENV DATA_DIR=/app/data CORPUS_DIR=/app/resources/corpus UI_DIR=/app/resources/ui PATH="/app/.venv/bin:$PATH"
# Settings profile: config/prod.env holds the non-secret live settings. Secrets (GOOGLE_API_KEY, DATABASE_URL,
# LANGSMITH_API_KEY, ...) come from the platform's runtime environment, never from the image.
COPY config ./config
ENV APP_ENV=prod
# Live instances have 1 GiB: cap glibc malloc arenas (one per thread by default) and the tokenizer/torch thread
# pools, which otherwise push the process over the limit on the first requests.
ENV MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2

# Bake the embedding model and the RAG index into the image (local embeddings: no API key needed).
COPY resources ./resources
RUN python -m vacation_agent.rag.ingest --corpus "$CORPUS_DIR" \
 && python -m vacation_agent.rag.refresh --seed
# Shared state for several instances: set DATABASE_URL (Postgres) at runtime, never here.

COPY docker-entrypoint.sh ./
RUN chmod +x docker-entrypoint.sh
EXPOSE 8000
ENTRYPOINT ["./docker-entrypoint.sh"]
