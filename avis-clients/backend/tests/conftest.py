"""Shared fixtures. Env is set BEFORE the app is imported (contract section 6)."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # avis-clients/
_TMP = Path(tempfile.mkdtemp(prefix="avis-tests-"))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(_TMP / 'test.db').as_posix()}")  # PostgreSQL: export DATABASE_URL=postgresql+psycopg://avis:avis@localhost:5433/avis_test (never the dev DB: tests reseed users and truncate tables)
os.environ["JWT_SECRET"] = "test-secret-not-for-prod-0123456789abcdef"
os.environ["ADMIN_PASSWORD"] = "admin-test-pass"
os.environ["ANALYST_PASSWORD"] = "analyst-test-pass"
os.environ.setdefault("MODELS_DIR", str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "nlp"))

from fastapi.testclient import TestClient  # noqa: E402

from app.db import Base  # noqa: E402
from app.deps import get_predictor  # noqa: E402
from app.main import create_app  # noqa: E402

LABELS = ("positif", "neutre", "negatif")


class FakePredictor:
    """Deterministic keyword rules -> scores."""
    version = "fake-v0"
    labels = list(LABELS)

    def predict(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            if any(w in low for w in ("bad", "terrible", "nul", "mauvais", "horrible")):
                label = "negatif"
            elif any(w in low for w in ("good", "great", "excellent", "super", "bien")):
                label = "positif"
            else:
                label = "neutre"
            scores = {k: 0.1 for k in LABELS}
            scores[label] = 0.8
            out.append({"label": label, "scores": scores})
        return out


class BrokenPredictor:
    version = "broken"
    labels = list(LABELS)

    def predict(self, texts):
        from avis_nlp.predictor import ModelUnavailable
        raise ModelUnavailable("model missing")


def _truncate():
    from app import db as dbmod
    engine = getattr(dbmod, "engine", None)
    if engine is None:
        return
    with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            if table.name != "users":
                conn.execute(table.delete())
        users = Base.metadata.tables.get("users")
        if users is not None:
            conn.execute(users.delete().where(users.c.username.notin_(["admin", "analyst"])))


@pytest.fixture
def app():
    application = create_app()
    application.dependency_overrides[get_predictor] = lambda: FakePredictor()
    yield application
    _truncate()


@pytest.fixture
def client(app):
    with TestClient(app) as c:  # runs startup: create_all + seed users
        yield c


def login(client, username, password):
    r = client.post("/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def admin_h(client):
    return login(client, "admin", os.environ["ADMIN_PASSWORD"])


@pytest.fixture
def analyst_h(client):
    return login(client, "analyst", os.environ["ANALYST_PASSWORD"])


def csv_bytes(rows, header="text,date,source,product"):
    return ("\n".join([header, *rows]) + "\n").encode("utf-8")


def upload(client, headers, data, name="r.csv"):
    return client.post("/sentiment/batch", headers=headers, files={"file": (name, data, "text/csv")})
