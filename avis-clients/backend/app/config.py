"""Settings read from the environment. Defaults are DEV ONLY."""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]  # avis-clients/



def _database_url(url: str) -> str:
    """Hosting providers (Railway, Heroku) give postgres:// or postgresql://; SQLAlchemy needs the psycopg 3 driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


DATABASE_URL = _database_url(os.getenv("DATABASE_URL", "postgresql+psycopg://avis:avis@localhost:5433/avis"))
JWT_SECRET = os.getenv("JWT_SECRET", "dev-only-change-me-please-32-bytes-min")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 8
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin-dev-pass")
ANALYST_PASSWORD = os.getenv("ANALYST_PASSWORD", "analyst-dev-pass")
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(REPO_DIR / "models")))
AVIS_NLP_PATH = Path(os.getenv("AVIS_NLP_PATH", str(REPO_DIR / "nlp")))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "5242880"))
MAX_BATCH_ROWS = int(os.getenv("MAX_BATCH_ROWS", "10000"))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
LOW_CONFIDENCE_THRESHOLD = 0.55
LABELS = ("positif", "neutre", "negatif")


def registry() -> dict:
    import json
    try:
        return json.loads((MODELS_DIR / "registry.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def active_version() -> str | None:
    """ACTIVE_MODEL overrides the registry's default, e.g. on a host where XLM-R does not fit in memory."""
    return os.getenv("ACTIVE_MODEL") or registry().get("active")


def available_versions() -> list[str]:
    return [v["version"] for v in registry().get("versions", [])]
