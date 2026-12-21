"""Human feedback loop + the two simulations that use real classification / real random draws."""
from datetime import date

from conftest import FakePredictor, csv_bytes, login, upload

from app.deps import get_predictor_loader
from app.services import twin_engine as engine

D = date(2026, 3, 1)


def _seed(client, h, n_good=6, n_bad=4):
    rows = [f"good review,{D},web,p1"] * n_good + [f"bad review,{D},web,p1"] * n_bad
    assert upload(client, h, csv_bytes(rows)).status_code == 201


def _first_review_id(client, h):
    return client.get("/history", headers=h).json()["items"][0]["id"]


# ------------------------------------------------------------------ feedback
def test_feedback_roundtrip_stats_and_export(client, analyst_h, admin_h):
    _seed(client, analyst_h)
    items = client.get("/history", headers=analyst_h).json()["items"]
    good = next(i for i in items if i["label"] == "positif")
    r = client.post("/sentiment/feedback", headers=analyst_h, json={"review_id": good["id"], "label": "negatif"})
    assert r.status_code == 201 and r.json()["changed"] is True and r.json()["predicted_label"] == "positif"
    # a second correction replaces the first (one row per review)
    r2 = client.post("/sentiment/feedback", headers=analyst_h, json={"review_id": good["id"], "label": "positif"})
    assert r2.json()["changed"] is False
    other = next(i for i in items if i["label"] == "negatif")
    client.post("/sentiment/feedback", headers=analyst_h, json={"review_id": other["id"], "label": "neutre"})
    s = client.get("/sentiment/feedback/stats", headers=analyst_h).json()
    assert s["total"] == 2 and s["disagreements"] == 1
    assert s["by_model"] == {"fake-v0": {"corrections": 2, "disagreements": 1}}
    assert s["by_corrected_label"] == {"positif": 1, "neutre": 1}
    # the stored prediction itself is untouched
    assert next(i for i in client.get("/history", headers=analyst_h).json()["items"] if i["id"] == good["id"])["label"] == "positif"
    # export: administrators only, text + corrected label
    assert client.get("/sentiment/feedback/export", headers=analyst_h).status_code == 403
    csv_text = client.get("/sentiment/feedback/export", headers=admin_h).text.splitlines()
    assert csv_text[0] == "text,label,model_version" and len(csv_text) == 3
    assert "good review,positif,fake-v0" in csv_text and "bad review,neutre,fake-v0" in csv_text


def test_feedback_errors(client, analyst_h, admin_h):
    _seed(client, analyst_h)
    rid = _first_review_id(client, analyst_h)
    assert client.post("/sentiment/feedback", headers=analyst_h, json={"review_id": 99999, "label": "positif"}).status_code == 404
    assert client.post("/sentiment/feedback", headers=analyst_h, json={"review_id": rid, "label": "super"}).status_code == 422
    assert client.post("/sentiment/feedback", json={"review_id": rid, "label": "positif"}).status_code == 401
    # admin may correct anyone's review
    assert client.post("/sentiment/feedback", headers=admin_h, json={"review_id": rid, "label": "neutre"}).status_code == 201


def test_feedback_cannot_touch_someone_elses_review(client, analyst_h, admin_h):
    assert upload(client, admin_h, csv_bytes([f"good review,{D},web,p1"] * 3)).status_code == 201
    rid = client.get("/history", headers=admin_h).json()["items"][0]["id"]
    assert client.post("/sentiment/feedback", headers=analyst_h, json={"review_id": rid, "label": "negatif"}).status_code == 403


# ------------------------------------------------------------------ inject_reviews
def test_inject_reviews_are_really_classified_and_added(client, analyst_h):
    _seed(client, analyst_h, 6, 4)
    client.app.dependency_overrides[get_predictor_loader] = lambda: (lambda v: FakePredictor())
    texts = ["bad service", "terrible", "good one", "something neutral", "bad again"]
    r = client.post("/digital-twin/simulate", headers=analyst_h, json={"type": "inject_reviews", "texts": texts})
    assert r.status_code == 201, r.text
    b, d = r.json(), r.json()["details"]
    assert d["injected"] == 5 and d["added"] == {"negatif": 3, "neutre": 1, "positif": 1}
    assert [i["label"] for i in d["items"]] == ["negatif", "negatif", "positif", "neutre", "negatif"]
    assert b["observed"]["total"] == 10 and b["simulated"]["total"] == 15
    assert b["simulated"]["counts"] == {"negatif": 7, "neutre": 1, "positif": 7}
    assert b["delta_pp"]["negatif"] > 0
    # nothing is written to the observed data
    assert client.get("/digital-twin/state", headers=analyst_h).json()["total"] == 10


def test_inject_reviews_validation(client, analyst_h):
    _seed(client, analyst_h)
    for texts in ([], [" "], ["x" * 5001]):
        assert client.post("/digital-twin/simulate", headers=analyst_h, json={"type": "inject_reviews", "texts": texts}).status_code == 422


# ------------------------------------------------------------------ monte carlo
def test_monte_carlo_engine_is_seeded_calibrated_and_monotone():
    counts = {"negatif": 200, "neutre": 100, "positif": 700}
    a = engine.monte_carlo(counts, 500, 3000, 1.0, 30)
    assert a == engine.monte_carlo(counts, 500, 3000, 1.0, 30)  # seeded
    lo, mid, hi = a["batch_share_p2_5_p50_p97_5"]["positif"]
    assert lo < 70 < hi and abs(mid - 70) < 2  # centred on the observed share
    assert sum(a["expected_batch_counts"].values()) in range(498, 503)
    boosted = engine.monte_carlo(counts, 500, 3000, 3.0, 30)
    assert boosted["batch_share_p2_5_p50_p97_5"]["negatif"][1] > a["batch_share_p2_5_p50_p97_5"]["negatif"][1] + 10
    assert boosted["prob_batch_negative_above_threshold"] > a["prob_batch_negative_above_threshold"]
    # more observed data -> narrower interval of the batch mix
    big = engine.monte_carlo({k: v * 50 for k, v in counts.items()}, 500, 3000, 1.0, 30)
    w = lambda m: m["batch_share_p2_5_p50_p97_5"]["positif"][2] - m["batch_share_p2_5_p50_p97_5"]["positif"][0]  # noqa: E731
    assert w(big) < w(a)


def test_monte_carlo_scenario(client, analyst_h):
    _seed(client, analyst_h, 60, 40)
    r = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "monte_carlo", "batch_size": 100, "draws": 1000, "negative_boost": 2.0, "threshold_pct": 50})
    assert r.status_code == 201, r.text
    d = r.json()["details"]
    assert d["draws"] == 1000 and d["batch_size"] == 100 and 0 <= d["prob_combined_negative_above_threshold"] <= 1
    assert r.json()["simulated"]["total"] == 200 and r.json()["delta_pp"]["negatif"] > 0
    assert client.post("/digital-twin/simulate", headers=analyst_h, json={"type": "monte_carlo", "batch_size": 0}).status_code == 422
