#!/bin/sh
set -eu
# Run database migrations unless disabled (e.g. when a separate migration job owns them).
if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
  echo "running migrations"
  alembic upgrade head
fi
# Each worker loads its own copy of the models; scale with replicas rather than many workers on GPU.
exec gunicorn app.main:app \
  --worker-class uvicorn.workers.UvicornWorker \
  --workers "${WEB_CONCURRENCY:-1}" \
  --bind "0.0.0.0:${PORT:-8000}" \
  --timeout "${GUNICORN_TIMEOUT:-120}" \
  --graceful-timeout 30 \
  --keep-alive 5 \
  --access-logfile -
