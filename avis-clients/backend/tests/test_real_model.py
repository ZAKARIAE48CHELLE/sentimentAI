"""T1/T2/T3 with the real served model. Skipped when models/registry.json is absent."""
import os

import pytest

from conftest import ROOT

def _has_weights(path):
    import json
    cfg_path = path / "config.json"
    if (path / "pipeline.joblib").exists() or (path / "hf" / "config.json").exists():
        return True
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("type") == "ensemble":
            return all(_has_weights(ROOT / "models" / m["version"]) for m in cfg.get("members", []))
    return False


def _active_has_weights():
    import json
    reg_path = ROOT / "models" / "registry.json"
    if not reg_path.exists():
        return False
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    active = os.getenv("ACTIVE_MODEL") or reg.get("active")  # same rule as app.config.active_version
    return bool(active) and _has_weights(ROOT / "models" / active)


pytestmark = [pytest.mark.real_model,
              pytest.mark.skipif(not _active_has_weights(),
                                 reason="active model weights not present in git")]


@pytest.fixture(scope="module")
def predictor():
    from avis_nlp.predictor import SentimentPredictor
    return SentimentPredictor(ROOT / "models", os.getenv("ACTIVE_MODEL"))


@pytest.mark.parametrize("text,label", [
    ("Excellent product, I love it, works perfectly and arrived fast!", "positif"),
    ("Terrible quality, it broke after one day. Waste of money, very disappointed.", "negatif"),
    pytest.param("The package was delivered on Tuesday.", "neutre",
                 marks=pytest.mark.xfail(reason="known limit: factual neutral sentences tend to be classed positif, see docs/EVALUATION.md")),
])
def test_t1_t2_t3_real(predictor, text, label):
    out = predictor.predict([text])[0]
    assert out["label"] == label, out
    assert abs(sum(out["scores"].values()) - 1) < 1e-6


def _versions():
    """Registered versions whose weights are present (XLM-R and v4 weights are not in git)."""
    import json
    versions = json.loads((ROOT / "models" / "registry.json").read_text(encoding="utf-8"))["versions"]
    return [v["version"] for v in versions if _has_weights(ROOT / "models" / v["path"])]


@pytest.mark.parametrize("text,label", [
    ("Excellent product, I love it, works perfectly and arrived fast!", "positif"),
    ("Terrible quality, it broke after one day. Waste of money, very disappointed.", "negatif"),
])
def test_every_registered_model_t1_t2(text, label):
    from avis_nlp.predictor import SentimentPredictor
    for version in _versions():
        out = SentimentPredictor(ROOT / "models", version).predict([text])[0]
        assert out["label"] == label, (version, out)


@pytest.fixture
def real_client(app):
    from fastapi.testclient import TestClient
    from app.deps import get_predictor
    app.dependency_overrides.pop(get_predictor, None)  # use the real models, not the fake
    with TestClient(app) as c:
        yield c


def _h(c):
    import os
    r = c.post("/auth/login", json={"username": "analyst", "password": os.environ["ANALYST_PASSWORD"]})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_compare_runs_every_model_and_stores_nothing(real_client):
    h = _h(real_client)
    before = real_client.get("/history", headers=h).json()["total"]
    r = real_client.post("/sentiment/compare", headers=h, json={"text": "Excellent product, I love it!"})
    assert r.status_code == 200, r.text
    body = r.json()
    ran = [x for x in body["results"] if x["error"] is None]  # models without weights are listed with an error
    assert [x["model_version"] for x in ran] == _versions()
    assert all(x["label"] == "positif" for x in ran), body
    assert body["agreement"] is True
    assert real_client.get("/history", headers=h).json()["total"] == before  # read-only


def test_predict_with_chosen_model_version(real_client):
    h = _h(real_client)
    for version in _versions():
        r = real_client.post(f"/sentiment/predict?model_version={version}", headers=h, json={"text": "Produit cassé, service nul"})
        assert r.status_code == 200 and r.json()["model_version"] == version, r.text
    stats = real_client.get("/sentiment/statistics", headers=h).json()
    assert set(_versions()) <= set(stats["model_versions"])  # statistics can be filtered by model


def test_unknown_model_version_404(real_client):
    r = real_client.post("/sentiment/predict?model_version=nope", headers=_h(real_client), json={"text": "ok"})
    assert r.status_code == 404 and r.json()["code"] == "MODEL_NOT_FOUND"


def test_models_info_lists_all_versions(real_client):
    info = real_client.get("/models/info", headers=_h(real_client)).json()
    loaded = [v for v in info["versions"] if v["loaded"]]
    assert [v["version"] for v in loaded] == _versions()
    assert all("macro_f1" in v["metrics"] for v in loaded)
