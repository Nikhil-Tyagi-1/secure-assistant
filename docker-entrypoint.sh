#!/bin/sh
set -e
python scripts/ingest.py
exec "$@"