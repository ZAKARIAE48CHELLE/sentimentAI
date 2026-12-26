#!/usr/bin/env bash
# Starts the API (private, inside the container) and the Streamlit interface (public, on $PORT).
set -euo pipefail

# A public deployment must never run with the development secrets written in the code.
for name in JWT_SECRET ADMIN_PASSWORD ANALYST_PASSWORD; do
  if [ -z "${!name:-}" ]; then
    echo "Missing environment variable $name: set it in the hosting provider before starting." >&2
    exit 1
  fi
done

export DATABASE_URL="${DATABASE_URL:-sqlite:////app/data/avis.db}"  # add a PostgreSQL service to keep data between deploys
export MODELS_DIR=/app/models AVIS_NLP_PATH=/app/nlp API_URL=http://127.0.0.1:8100

(cd /app/backend && exec uvicorn app.main:app --host 127.0.0.1 --port 8100) &
# The public port opens only once the API answers (models loaded): no "server unreachable" on a cold start.
until python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/health', timeout=2)" 2>/dev/null; do
  jobs -r | grep -q . || { echo "The API stopped during startup." >&2; exit 1; }
  sleep 1
done
# Behind a proxy the browser's origin differs from the container's host name: allow it for the WebSocket.
origin=()
if [ -n "${PUBLIC_ORIGIN:-}" ]; then origin=(--server.corsAllowedOrigins="$PUBLIC_ORIGIN"); fi
(cd /app/frontend && exec streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port="${PORT:-8501}" --server.headless=true "${origin[@]}") &
wait -n  # if either process stops, stop the container so the host restarts it
exit 1
