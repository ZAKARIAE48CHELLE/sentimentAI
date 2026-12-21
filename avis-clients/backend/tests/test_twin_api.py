"""Digital Twin API: enriched state, history, projection, alerts, the four scenario types, rerun/delete/compare."""
from datetime import date, timedelta

import pytest
from conftest import FakePredictor, csv_bytes, login, upload
from sqlalchemy import create_engine, inspect, text

from app.deps import get_predictor_loader
from app.errors import ApiError

DAY0 = date(2026, 3, 1)


def _rows(day, n_pos, n_neu, n_neg, source="web", product="p1"):
    return ([f"good review,{day},{source},{product}"] * n_pos + [f"meh review,{day},{source},{product}"] * n_neu
            + [f"bad review,{day},{source},{product}"] * n_neg)


def seed(client, h, rows):
    r = upload(client, h, csv_bytes(rows))
    assert r.status_code == 201, r.text
    return r


def ramp(client, h, days=8, per_day=40):
    """Negative share climbs from 20 % to 90 % over the days; real rows through the real import path."""
    rows = []
    for i in range(days):
        neg = 8 + 4 * i
        rows += _rows(DAY0 + timedelta(days=i), per_day - neg - 4, 4, neg)
    seed(client, h, rows)


# ------------------------------------------------------------------ state
def test_state_has_kpis_intervals_and_quality(client, analyst_h):
    ramp(client, analyst_h)
    s = client.get("/digital-twin/state", headers=analyst_h, params={"granularity": "auto"}).json()
    assert s["granularity"] == "day" and len(s["by_period"]) == 8
    assert s["total"] == 320 and s["kpis"]["index"] == round(s["shares"]["positif"] - s["shares"]["negatif"], 2)
    lo, hi = s["kpis"]["ci"]["negatif"]
    assert lo < s["shares"]["negatif"] < hi
    assert s["kpis"]["models"] == {"fake-v0": 320} and s["data_quality"]["sufficient_volume"] is True
    assert s["data_quality"]["earliest_review"] == "2026-03-01" and s["data_quality"]["span_days"] == 7
    assert all("index" in p for p in s["by_period"])
    default = client.get("/digital-twin/state", headers=analyst_h).json()
    assert default["granularity"] == "month" and len(default["by_period"]) == 1  # backward-compatible default


def test_state_warns_when_volume_is_too_small(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 2, 1, 1))
    q = client.get("/digital-twin/state", headers=analyst_h).json()["data_quality"]
    assert q["sufficient_volume"] is False and "insuffisant" in q["warnings"][0]


def test_state_empty_scope(client, analyst_h):
    s = client.get("/digital-twin/state", headers=analyst_h).json()
    assert s["total"] == 0 and s["kpis"]["avg_confidence"] == 0 and s["data_quality"]["warnings"]


# ------------------------------------------------------------------ history
def test_history_diff_and_refresh(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 10, 5, 5))
    seed(client, analyst_h, _rows(DAY0 + timedelta(days=1), 0, 0, 20))
    items = client.get("/digital-twin/history", headers=analyst_h).json()["items"]
    assert [i["total"] for i in items] == [20, 40]  # oldest first, cumulative
    a, b = items
    d = client.get("/digital-twin/diff", headers=analyst_h, params={"base_snapshot_id": a["snapshot_id"],
                                                                    "target_snapshot_id": b["snapshot_id"]}).json()
    assert d["added_reviews"] == 20 and d["delta_pp"]["negatif"] == round(b["shares"]["negatif"] - a["shares"]["negatif"], 2)
    assert d["delta_pp"]["negatif"] > 0 and d["index_delta"] < 0
    live = client.get("/digital-twin/diff", headers=analyst_h, params={"base_snapshot_id": a["snapshot_id"]}).json()
    assert live["target"]["total"] == 40 and live["target"]["snapshot_id"] is None
    assert client.get("/digital-twin/diff", headers=analyst_h, params={"base_snapshot_id": 99999}).status_code == 404

    r = client.post("/digital-twin/refresh", headers=analyst_h)
    assert r.status_code == 201 and r.json()["snapshot_id"] > b["snapshot_id"] and r.json()["total"] == 40
    assert len(client.get("/digital-twin/history", headers=analyst_h, params={"limit": 2}).json()["items"]) == 2


# ------------------------------------------------------------------ projection
def test_forecast_projects_the_real_trend(client, analyst_h):
    ramp(client, analyst_h)
    f = client.get("/digital-twin/forecast", headers=analyst_h, params={"horizon": 3}).json()
    assert f["kind"] == "projected" and f["granularity"] == "day" and f["periods_used"] == 8
    assert [p["period"] for p in f["forecast"]] == ["2026-03-09", "2026-03-10", "2026-03-11"]
    assert f["trend"]["negatif"]["significant"] is True and f["trend"]["negatif"]["slope_pp_per_period"] > 5
    assert f["forecast"][0]["shares"]["negatif"] > f["history"][-1]["shares"]["negatif"] - 10
    for p in f["forecast"]:
        assert sum(p["shares"].values()) == pytest.approx(100, abs=0.1) and p["lower"]["negatif"] <= p["upper"]["negatif"]
    assert f["backtest"]["beats_naive"] is True and f["reliable"] is True and "certaine" in f["disclaimer"]


def test_forecast_refuses_short_history(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 20, 5, 5) + _rows(DAY0 + timedelta(days=1), 20, 5, 5))
    r = client.get("/digital-twin/forecast", headers=analyst_h)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_HISTORY"


def test_forecast_does_not_touch_observed_data(client, analyst_h):
    ramp(client, analyst_h)
    before = client.get("/digital-twin/state", headers=analyst_h).json()
    client.get("/digital-twin/forecast", headers=analyst_h)
    client.get("/digital-twin/alerts", headers=analyst_h)
    after = client.get("/digital-twin/state", headers=analyst_h).json()
    assert (before["total"], before["snapshot_id"], before["counts"]) == (after["total"], after["snapshot_id"], after["counts"])
    assert client.get("/digital-twin/scenarios", headers=analyst_h).json()["total"] == 0


# ------------------------------------------------------------------ alerts
def test_alerts_find_the_atypical_day_and_segment(client, analyst_h):
    rows = []
    for i in range(9):
        day = DAY0 + timedelta(days=i)
        neg = 70 if i == 4 else 20  # one bad day out of nine
        rows += _rows(day, 100 - neg, 0, neg, product="calm") + _rows(day, 100 - neg - 15, 0, neg + 15, product="rocky")
    seed(client, analyst_h, rows)
    a = client.get("/digital-twin/alerts", headers=analyst_h, params={"negative_threshold": 40}).json()
    kinds = {(x["type"], x["scope"]) for x in a["alerts"]}
    assert ("period_anomaly", "période 2026-03-05") in kinds
    assert ("segment_anomaly", "produit « rocky »") in kinds or ("segment_anomaly", "produit « calm »") in kinds
    assert a["summary"]["critical"] + a["summary"]["warning"] == len([x for x in a["alerts"] if x["severity"] != "info"])
    assert [x["severity"] for x in a["alerts"]] == sorted((x["severity"] for x in a["alerts"]), key=["critical", "warning", "info"].index)
    day_alert = next(x for x in a["alerts"] if x["scope"] == "période 2026-03-05" and x["metrics"]["label"] == "negatif")
    assert day_alert["metrics"]["share"] == 77.5 and day_alert["metrics"]["n"] == 200  # (70 + 85) / 200, from the stored predictions
    assert day_alert["metrics"]["rest_share"] == pytest.approx(100 * 8 * (20 + 35) / 1600, abs=0.01) and day_alert["metrics"]["z"] > 3
    assert "77.5" in day_alert["message"] and "négatifs" in day_alert["message"]
    assert day_alert["severity"] in ("critical", "warning") and day_alert["metrics"]["bad"] is True
    rocky = next(x for x in a["alerts"] if x["scope"] == "produit « rocky »" and x["type"] == "segment_anomaly")
    assert rocky["severity"] != "info" and "défavorable" in rocky["message"]
    calm = [x for x in a["alerts"] if x["scope"] == "produit « calm »" and x["type"] == "segment_anomaly"]
    assert all(x["severity"] == "info" and "favorable" in x["message"] for x in calm)  # good news is never an alarm


def test_alerts_threshold_depends_on_the_parameter(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 40, 0, 60))  # 60 % negative, 100 reviews
    low = client.get("/digital-twin/alerts", headers=analyst_h, params={"negative_threshold": 50}).json()
    assert any(x["type"] == "threshold" and x["scope"] == "global" for x in low["alerts"])
    high = client.get("/digital-twin/alerts", headers=analyst_h, params={"negative_threshold": 80}).json()
    assert not any(x["type"] == "threshold" for x in high["alerts"])


def test_alerts_say_when_volume_is_insufficient(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 1, 0, 3))
    a = client.get("/digital-twin/alerts", headers=analyst_h).json()
    assert [x["type"] for x in a["alerts"]] == ["insufficient_volume"] and a["alerts"][0]["severity"] == "info"


# ------------------------------------------------------------------ scenarios
def test_scenario_reach_target(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 50, 20, 30))
    r = client.post("/digital-twin/simulate", headers=analyst_h, json={"type": "reach_target", "label": "negatif", "target_pct": 50})
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["details"]["required_reviews"] == 40 and b["details"]["direction"] == "up"
    assert b["simulated"]["total"] == 140 and b["simulated"]["shares"]["negatif"] == 50.0
    assert b["observed"]["total"] == 100 and b["delta_pp"]["negatif"] == 20.0
    down = client.post("/digital-twin/simulate", headers=analyst_h, json={"type": "reach_target", "label": "negatif", "target_pct": 20}).json()
    assert down["details"]["direction"] == "down" and down["simulated"]["shares"]["negatif"] == 20.0
    assert down["simulated"]["counts"]["negatif"] == 30


def test_scenario_reach_target_unreachable_and_invalid(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 0, 0, 40))
    r = client.post("/digital-twin/simulate", headers=analyst_h, json={"type": "reach_target", "label": "negatif", "target_pct": 10})
    assert r.status_code == 422 and r.json()["code"] == "UNREACHABLE_TARGET"
    for bad in (0, 100, 150):
        assert client.post("/digital-twin/simulate", headers=analyst_h,
                           json={"type": "reach_target", "label": "negatif", "target_pct": bad}).status_code == 422


class FlipPredictor(FakePredictor):
    """A different model: swaps positive and negative, keeps neutral."""
    version = "flip-v0"

    def predict(self, texts):
        swap = {"positif": "negatif", "negatif": "positif", "neutre": "neutre"}
        out = super().predict(texts)
        for o in out:
            o["label"] = swap[o["label"]]
            o["scores"] = {swap[k]: v for k, v in o["scores"].items()}
        return out


def _loader(client, mapping):
    def load(version):
        if version not in mapping:
            raise ApiError(404, f"Version de modèle inconnue : {version}", "MODEL_NOT_FOUND")
        return mapping[version]
    client.app.dependency_overrides[get_predictor_loader] = lambda: load


def test_scenario_model_counterfactual_reclassifies_real_reviews(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 60, 20, 20))
    _loader(client, {"flip-v0": FlipPredictor()})
    r = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "model_counterfactual", "model_version": "flip-v0", "sample_size": 50})
    assert r.status_code == 201, r.text
    b, d = r.json(), r.json()["details"]
    assert d["sample_size"] == 50 and d["population"] == 100 and d["stored_models"] == {"fake-v0": 50}
    assert b["observed"]["total"] == b["simulated"]["total"] == 50
    # observed is measured on the same sample; the flip model swaps pos/neg exactly
    assert b["simulated"]["counts"]["positif"] == b["observed"]["counts"]["negatif"]
    assert b["simulated"]["counts"]["negatif"] == b["observed"]["counts"]["positif"]
    assert d["agreement_pct"] == round(100 * b["observed"]["counts"]["neutre"] / 50, 2)
    assert d["transitions"]["positif"]["negatif"] == b["observed"]["counts"]["positif"]
    # deterministic: same request, same sample
    again = client.post("/digital-twin/simulate", headers=analyst_h,
                        json={"type": "model_counterfactual", "model_version": "flip-v0", "sample_size": 50}).json()
    assert again["observed"]["counts"] == b["observed"]["counts"]


def test_scenario_model_counterfactual_errors(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 30, 5, 5))
    _loader(client, {})
    r = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "model_counterfactual", "model_version": "nope", "sample_size": 30})
    assert r.status_code == 404 and r.json()["code"] == "MODEL_NOT_FOUND"
    from conftest import BrokenPredictor
    _loader(client, {"broken": BrokenPredictor()})
    r = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "model_counterfactual", "model_version": "broken", "sample_size": 30})
    assert r.status_code == 503 and r.json()["code"] == "MODEL_UNAVAILABLE"
    assert client.get("/digital-twin/scenarios", headers=analyst_h).json()["total"] == 0  # failures store nothing
    assert client.post("/digital-twin/simulate", headers=analyst_h,
                       json={"type": "model_counterfactual", "model_version": "x", "sample_size": 5}).status_code == 422


def test_new_scenarios_never_modify_observed_data(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 50, 20, 30))
    _loader(client, {"flip-v0": FlipPredictor()})
    before = client.get("/digital-twin/state", headers=analyst_h).json()
    stats = client.get("/sentiment/statistics", headers=analyst_h).json()["counts"]
    for body in ({"type": "reach_target", "label": "negatif", "target_pct": 60},
                 {"type": "model_counterfactual", "model_version": "flip-v0", "sample_size": 40}):
        assert client.post("/digital-twin/simulate", headers=analyst_h, json=body).status_code == 201
    after = client.get("/digital-twin/state", headers=analyst_h).json()
    assert (before["counts"], before["snapshot_id"]) == (after["counts"], after["snapshot_id"])
    assert client.get("/sentiment/statistics", headers=analyst_h).json()["counts"] == stats


def test_rerun_applies_the_same_hypothesis_to_current_data(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 50, 20, 30))
    first = client.post("/digital-twin/simulate", headers=analyst_h,
                        json={"type": "add_reviews", "label": "negatif", "percent": 10, "name": "base", "source": "web"}).json()
    seed(client, analyst_h, _rows(DAY0, 100, 0, 0))  # the world changed
    r = client.post(f"/digital-twin/scenarios/{first['scenario_id']}/rerun", headers=analyst_h)
    assert r.status_code == 201, r.text
    second = r.json()
    assert second["scenario_id"] != first["scenario_id"] and second["name"] == "base (rejoué)"
    assert second["details"]["rerun_of"] == first["scenario_id"]
    assert second["observed"]["total"] == 200 and first["observed"]["total"] == 100
    assert second["params"]["source"] == "web" and second["params"]["percent"] == 10
    assert client.post("/digital-twin/scenarios/9999/rerun", headers=analyst_h).status_code == 404


def test_compare_scenarios(client, analyst_h):
    seed(client, analyst_h, _rows(DAY0, 50, 20, 30))
    ids = [client.post("/digital-twin/simulate", headers=analyst_h, json=b).json()["scenario_id"] for b in (
        {"type": "add_reviews", "label": "negatif", "percent": 10},
        {"type": "shift_share", "from_label": "positif", "to_label": "negatif", "points": 5},
        {"type": "reach_target", "label": "negatif", "target_pct": 50})]
    r = client.get("/digital-twin/scenarios/compare", headers=analyst_h, params={"ids": f"{ids[2]},{ids[0]},{ids[1]}"})
    assert r.status_code == 200
    assert [s["scenario_id"] for s in r.json()["scenarios"]] == [ids[2], ids[0], ids[1]]  # caller's order
    assert client.get("/digital-twin/scenarios/compare", headers=analyst_h, params={"ids": str(ids[0])}).status_code == 400
    assert client.get("/digital-twin/scenarios/compare", headers=analyst_h, params={"ids": "a,b"}).status_code == 400
    assert client.get("/digital-twin/scenarios/compare", headers=analyst_h, params={"ids": f"{ids[0]},9999"}).status_code == 404
    assert client.get("/digital-twin/scenarios/compare", headers=analyst_h, params={"ids": ",".join(map(str, range(1, 8)))}).status_code == 400


def test_delete_scenario_permissions(client, analyst_h, admin_h):
    seed(client, analyst_h, _rows(DAY0, 50, 20, 30))
    sid = client.post("/digital-twin/simulate", headers=analyst_h, json={"type": "add_reviews", "label": "negatif", "percent": 5}).json()["scenario_id"]
    assert client.post("/admin/users", headers=admin_h, json={"username": "other", "password": "other-password-1", "role": "analyst"}).status_code == 201
    other = login(client, "other", "other-password-1")
    assert client.delete(f"/digital-twin/scenarios/{sid}", headers=other).status_code == 403
    assert client.get(f"/digital-twin/scenarios/{sid}", headers=other).status_code == 200
    assert client.delete(f"/digital-twin/scenarios/{sid}", headers=analyst_h).status_code == 204
    assert client.get(f"/digital-twin/scenarios/{sid}", headers=analyst_h).status_code == 404
    assert client.delete(f"/digital-twin/scenarios/{sid}", headers=analyst_h).status_code == 404
    sid2 = client.post("/digital-twin/simulate", headers=analyst_h, json={"type": "add_reviews", "label": "negatif", "percent": 5}).json()["scenario_id"]
    assert client.delete(f"/digital-twin/scenarios/{sid2}", headers=admin_h).status_code == 204  # admin may
    assert client.get("/digital-twin/state", headers=analyst_h).json()["total"] == 100  # observed data intact


# ------------------------------------------------------------------ access control and migration
@pytest.mark.parametrize("method,path", [
    ("get", "/digital-twin/state"), ("post", "/digital-twin/refresh"), ("get", "/digital-twin/history"),
    ("get", "/digital-twin/diff?base_snapshot_id=1"), ("get", "/digital-twin/forecast"), ("get", "/digital-twin/alerts"),
    ("get", "/digital-twin/scenarios/compare?ids=1,2"), ("post", "/digital-twin/scenarios/1/rerun"), ("delete", "/digital-twin/scenarios/1")])
def test_twin_endpoints_require_authentication(client, method, path):
    assert getattr(client, method)(path).status_code == 401


def test_bad_parameters_are_rejected(client, analyst_h):
    for path, params in (("/digital-twin/forecast", {"horizon": 0}), ("/digital-twin/forecast", {"horizon": 99}),
                         ("/digital-twin/forecast", {"granularity": "year"}), ("/digital-twin/alerts", {"z_threshold": 0}),
                         ("/digital-twin/state", {"granularity": "hour"})):
        assert client.get(path, headers=analyst_h, params=params).status_code == 422
    r = client.get("/digital-twin/forecast", headers=analyst_h, params={"date_from": "2026-05-01", "date_to": "2026-01-01"})
    assert r.status_code == 400


def test_old_database_gets_the_details_column():
    from app import db as dbmod

    eng = create_engine("sqlite://")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE twin_scenarios (id INTEGER PRIMARY KEY, name VARCHAR(200))"))
        c.execute(text("INSERT INTO twin_scenarios (id, name) VALUES (1, 'avant')"))
    dbmod._ensure_columns(eng)
    dbmod._ensure_columns(eng)  # idempotent
    assert "details" in {c["name"] for c in inspect(eng).get_columns("twin_scenarios")}
    with eng.connect() as c:
        assert c.execute(text("SELECT name, details FROM twin_scenarios")).one() == ("avant", None)
