"""Streamlit Community Cloud entry point: starts the API inside this process, then runs the interface.

Cloud runs one Streamlit script and nothing else, so this does in Python what avis-clients/deploy/start.sh does
in the Docker image. Local development keeps using docker-compose.yml.
"""
import os
import runpy
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent / "avis-clients"
SECRETS = ("JWT_SECRET", "ADMIN_PASSWORD", "ANALYST_PASSWORD")
API_PORT = 8100


def _secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "")) or os.getenv(name, "")
    except Exception:  # no secrets.toml at all (local run): environment only
        return os.getenv(name, "")


# A public deployment must never run with the development secrets written in the code.
missing = [n for n in SECRETS if not _secret(n)]
if missing:
    st.error(f"Secrets manquants : {', '.join(missing)}. Ajoutez-les dans les paramètres de l'app (Secrets).")
    st.stop()

for name in SECRETS:
    os.environ[name] = _secret(name)
# shortcut: SQLite on the instance disk is wiped on every redeploy; set a DATABASE_URL secret (PostgreSQL) to keep data.
os.environ.setdefault("DATABASE_URL", _secret("DATABASE_URL") or f"sqlite:///{Path(tempfile.gettempdir()) / 'avis.db'}")
os.environ.setdefault("ACTIVE_MODEL", _secret("ACTIVE_MODEL") or "sentiment-ensemble-v4")  # XLM-R does not fit here
os.environ.setdefault("MODELS_DIR", str(APP / "models"))
os.environ.setdefault("AVIS_NLP_PATH", str(APP / "nlp"))
os.environ["API_URL"] = f"http://127.0.0.1:{API_PORT}"
for path in (APP / "backend", APP / "frontend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@st.cache_resource(show_spinner="Démarrage du service et chargement des modèles…")
def start_api() -> None:
    """Once per server process: the API in a background thread, ready when /health answers."""
    import uvicorn

    from app.main import app

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=API_PORT, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(f"{os.environ['API_URL']}/health", timeout=2)
            return
        except OSError:
            if not thread.is_alive():
                raise RuntimeError("L'API s'est arrêtée au démarrage.")
            time.sleep(1)
    raise RuntimeError("L'API n'a pas répondu à temps.")


start_api()
runpy.run_path(str(APP / "frontend" / "streamlit_app.py"), run_name="__main__")
