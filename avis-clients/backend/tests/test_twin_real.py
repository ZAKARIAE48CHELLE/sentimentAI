"""Digital Twin on REAL data with the REAL models: ~1,300 genuine airline tweets (Feb 2015, samples/airline_tweets_real.csv)
classified by the served SVM, then every twin feature exercised. Skipped when the model files are absent."""
import csv
import io
import json
import os

import pytest
from conftest import ROOT, upload

_REG = json.loads((ROOT / "models" / "registry.json").read_text(encoding="utf-8"))
ACTIVE = os.getenv("ACTIVE_MODEL") or _REG["active"]  # whichever model the app serves (same rule as app.config)

def _has_weights(path):
    if (path / "pipeline.joblib").exists() or (path / "hf" / "config.json").exists():
        return True
    cfg_path = path / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("type") == "ensemble":
            return all(_has_weights(ROOT / "models" / m["version"]) for m in cfg.get("members", []))
    return False


OTHER = next((v["version"] for v in _REG["versions"] if v["version"] != ACTIVE and _has_weights(ROOT / "models" / v["version"])), ACTIVE)

pytestmark = [pytest.mark.real_model,
              pytest.mark.skipif(not _has_weights(ROOT / "models" / ACTIVE) or OTHER == ACTIVE, reason="active model weights missing"),
              pytest.mark.skipif(not (ROOT / "samples" / "airline_tweets_real.csv").exists(), reason="sample file missing")]


@pytest.fixture
def real(app):
    from fastapi.testclient import TestClient

    from app.deps import get_predictor
    app.dependency_overrides.pop(get_predictor, None)  # the real models, not the keyword fake
    with TestClient(app) as c:
        yield c


@pytest.fixture
def seeded(real, analyst_h):
    with open(ROOT / "samples" / "airline_tweets_real.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[::6]
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=["id", "text", "date", "source", "product"])
    w.writeheader()
    w.writerows(rows)
    r = upload(real, analyst_h, out.getvalue().encode("utf-8"))
    assert r.status_code == 201, r.text
    assert r.json()["model_version"] == ACTIVE and r.json()["invalid_rows"] == 0
    return real, analyst_h, len(rows)


def test_observed_state_matches_the_real_predictions(seeded):
    c, h, n = seeded
    s = c.get("/digital-twin/state", headers=h, params={"granularity": "auto"}).json()
    stats = c.get("/sentiment/statistics", headers=h).json()
    assert s["total"] == n and s["counts"] == stats["counts"]  # the twin and the statistics agree
    assert sum(s["counts"].values()) == n and sum(s["shares"].values()) == pytest.approx(100, abs=0.05)
    assert s["granularity"] == "day" and len(s["by_period"]) == 8
    assert s["shares"]["negatif"] > 50 and s["index"] < 0  # airline tweets are mostly complaints
    assert set(s["by_product"]) == {"United", "US Airways", "American", "Southwest", "Delta", "Virgin America"}
    assert s["kpis"]["models"] == {ACTIVE: n} and 0.5 < s["kpis"]["avg_confidence"] <= 1
    lo, hi = s["kpis"]["ci"]["negatif"]
    assert lo < s["shares"]["negatif"] < hi and hi - lo < 8  # ~1,300 reviews -> a few points of uncertainty


def test_projection_and_alerts_on_real_data(seeded):
    c, h, _ = seeded
    f = c.get("/digital-twin/forecast", headers=h, params={"horizon": 3}).json()
    assert f["kind"] == "projected" and f["periods_used"] == 8 and len(f["forecast"]) == 3
    assert f["forecast"][0]["period"] == "2015-02-25"
    assert f["backtest"]["mae_pp"] is not None and isinstance(f["reliable"], bool)
    for p in f["forecast"]:
        assert sum(p["shares"].values()) == pytest.approx(100, abs=0.2)
    a = c.get("/digital-twin/alerts", headers=h, params={"negative_threshold": 50}).json()
    assert any(x["type"] == "threshold" and x["scope"] == "global" for x in a["alerts"])
    assert any(x["scope"].startswith("produit") for x in a["alerts"])  # real airlines differ significantly


def test_counterfactual_with_the_other_real_model(seeded):
    c, h, n = seeded
    r = c.post("/digital-twin/simulate", headers=h, json={"type": "model_counterfactual", "model_version": OTHER, "sample_size": 400})
    assert r.status_code == 201, r.text
    b, d = r.json(), r.json()["details"]
    assert d["sample_size"] == 400 and d["population"] == n and d["stored_models"] == {ACTIVE: 400}
    assert 70 < d["agreement_pct"] < 100  # two real models on the same tweets mostly, but not always, agree
    moves = d["transitions"]
    assert sum(sum(row.values()) for row in moves.values()) == 400
    assert d["agreement_pct"] == pytest.approx(100 * sum(moves[k][k] for k in moves) / 400, abs=0.01)
    assert b["observed"]["total"] == b["simulated"]["total"] == 400 and b["simulated"]["counts"] != b["observed"]["counts"]


def test_reach_target_on_a_real_segment(seeded):
    c, h, _ = seeded
    st = c.get("/digital-twin/state", headers=h, params={"product": "United"}).json()
    r = c.post("/digital-twin/simulate", headers=h, json={"type": "reach_target", "label": "negatif", "target_pct": 90, "product": "United"}).json()
    need, k, total = r["details"]["required_reviews"], st["counts"]["negatif"], st["total"]
    assert r["observed"]["total"] == total and (k + need) / (total + need) >= 0.9 > (k + need - 1) / (total + need - 1)
