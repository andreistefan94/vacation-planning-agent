#!/bin/sh
set -e
# The RAG index is normally built into the image; reload it from the snapshot if DATA_DIR was mounted empty.
if [ ! -d "$DATA_DIR/chroma" ] && [ -d "$CORPUS_DIR" ]; then
  { python -m vacation_agent.rag.ingest --from-snapshot --corpus "$CORPUS_DIR" \
    && python -m vacation_agent.rag.refresh --seed; } \
    || echo "RAG ingestion failed; continuing without guides"
fi
exec uvicorn vacation_agent.api.app:app --host 0.0.0.0 --port "${PORT:-8000}"
