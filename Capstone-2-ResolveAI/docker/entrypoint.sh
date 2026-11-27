#!/bin/sh
# Build the database, models and policy index on first start (idempotent), then serve the API.
set -e
python -m resolveai setup
exec python -m resolveai serve --host 0.0.0.0 --port "${PORT:-8000}"
