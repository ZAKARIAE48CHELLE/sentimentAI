from conftest import csv_bytes, upload

ROWS = [
    "good a,2026-01-05,web,p1",
    "good b,2026-01-20,web,p1",
    "bad c,2026-02-03,store,p2",
    "meh d,2026-02-04,,p2",
]


def _seed(client, h):
    assert upload(client, h, csv_bytes(ROWS)).status_code == 201


def test_statistics_and_filters(client, analyst_h):
    _seed(client, analyst_h)
    s = client.get("/sentiment/statistics", headers=analyst_h).json()
    assert s["total"] == 4
    assert s["counts"] == {"positif": 2, "neutre": 1, "negatif": 1}
    assert s["shares"]["positif"] == 50.0
    assert "inconnue" in {b["source"] for b in s["by_source"]}
    f = client.get("/sentiment/statistics", headers=analyst_h,
                   params={"source": "web", "date_from": "2026-01-10"}).json()
    assert f["total"] == 1
    lab = client.get("/sentiment/statistics", headers=analyst_h, params={"label": "negatif"}).json()
    assert lab["total"] == 1
    m = client.get("/sentiment/statistics", headers=analyst_h,
                   params={"granularity": "month"}).json()
    assert len(m["timeseries"]) == 2
    mv = client.get("/sentiment/statistics", headers=analyst_h,
                    params={"model_version": "other"}).json()
    assert mv["total"] == 0


def test_statistics_bad_range_400(client, analyst_h):
    r = client.get("/sentiment/statistics", headers=analyst_h,
                   params={"date_from": "2026-03-01", "date_to": "2026-01-01"})
    assert r.status_code == 400


def test_twin_updated_after_import(client, analyst_h):
    before = client.get("/digital-twin/state", headers=analyst_h).json()
    _seed(client, analyst_h)
    after = client.get("/digital-twin/state", headers=analyst_h).json()
    assert after["kind"] == "observed"
    assert after["total"] == before["total"] + 4
    assert after["snapshot_id"] != before.get("snapshot_id")
    assert after["by_source"]["web"]["total"] == 2
    assert after["by_product"]["p2"]["total"] == 2
    assert {p["period"] for p in after["by_period"]} == {"2026-01", "2026-02"}


def test_t7_simulate_more_negative(client, analyst_h):
    rows = ["good x,2026-01-01,web,p"] * 6 + ["meh,2026-01-01,web,p"] * 2 + ["bad,2026-01-01,web,p"] * 2
    assert upload(client, analyst_h, csv_bytes(rows)).status_code == 201
    state_before = client.get("/digital-twin/state", headers=analyst_h).json()
    stats_before = client.get("/sentiment/statistics", headers=analyst_h).json()

    r = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "add_reviews", "label": "negatif", "percent": 10, "name": "t7"})
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["kind"] == "simulated" and b["author"] == "analyst"
    assert b["observed"]["total"] == 10
    assert b["simulated"]["total"] == 11
    assert b["simulated"]["counts"]["negatif"] == 3
    assert b["delta_pp"]["negatif"] == round(3 / 11 * 100 - 20, 2)
    assert b["delta_pp"]["positif"] == round(6 / 11 * 100 - 60, 2)

    state_after = client.get("/digital-twin/state", headers=analyst_h).json()
    stats_after = client.get("/sentiment/statistics", headers=analyst_h).json()
    for k in ("total", "counts", "shares", "snapshot_id"):
        assert state_after[k] == state_before[k]
    assert stats_after["counts"] == stats_before["counts"]

    got = client.get(f"/digital-twin/scenarios/{b['scenario_id']}", headers=analyst_h)
    assert got.status_code == 200
    lst = client.get("/digital-twin/scenarios", headers=analyst_h).json()
    assert "t7" in str(lst)


def test_simulate_shift_share(client, analyst_h):
    _seed(client, analyst_h)
    b = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "shift_share", "from_label": "positif",
                          "to_label": "negatif", "points": 5}).json()
    assert b["delta_pp"]["positif"] == -5.0 and b["delta_pp"]["negatif"] == 5.0


def test_simulate_empty_scope_422(client, analyst_h):
    r = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "add_reviews", "label": "negatif", "percent": 10})
    assert r.status_code == 422


def test_simulate_bad_percent_422(client, analyst_h):
    _seed(client, analyst_h)
    r = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "add_reviews", "label": "negatif", "percent": 0})
    assert r.status_code == 422


def test_unknown_scenario_404(client, analyst_h):
    assert client.get("/digital-twin/scenarios/999999", headers=analyst_h).status_code == 404


def test_history_and_diff(client, analyst_h):
    _seed(client, analyst_h)
    r_ref = client.post("/digital-twin/refresh", headers=analyst_h)
    assert r_ref.status_code == 201
    hist = client.get("/digital-twin/history", headers=analyst_h, params={"limit": 10}).json()
    assert len(hist["items"]) >= 2
    base_id = hist["items"][0]["snapshot_id"]
    diff = client.get("/digital-twin/diff", headers=analyst_h, params={"base_snapshot_id": base_id}).json()
    assert diff["added_reviews"] == 0
    assert diff["index_delta"] == 0.0
    assert client.get("/digital-twin/diff", headers=analyst_h, params={"base_snapshot_id": 999999}).status_code == 404


def test_forecast_valid_and_insufficient(client, analyst_h):
    _seed(client, analyst_h)
    r_short = client.get("/digital-twin/forecast", headers=analyst_h, params={"granularity": "month", "horizon": 3})
    assert r_short.status_code == 422
    assert r_short.json()["code"] == "INSUFFICIENT_HISTORY"

    rows = [f"{'bad' if i % 2 == 0 else 'good'} {i},2026-03-0{i + 1},web,p1" for i in range(6)]
    assert upload(client, analyst_h, csv_bytes(rows)).status_code == 201
    fc = client.get("/digital-twin/forecast", headers=analyst_h,
                    params={"granularity": "day", "date_from": "2026-03-01", "horizon": 4})
    assert fc.status_code == 200, fc.text
    body = fc.json()
    assert body["kind"] == "projected"
    assert body["periods_used"] == 6
    assert len(body["forecast"]) == 4
    assert "backtest" in body and "trend" in body


def test_forecast_huge_gap_uses_median_and_warns(client, analyst_h):
    rows = [f"{'bad' if i % 2 == 0 else 'good'} {i},2025-01-0{i + 1},web,p1" for i in range(5)]
    rows.append("good late,2026-12-22,web,p1")
    assert upload(client, analyst_h, csv_bytes(rows)).status_code == 201
    fc = client.get("/digital-twin/forecast", headers=analyst_h,
                    params={"granularity": "day", "horizon": 3})
    assert fc.status_code == 200, fc.text
    body = fc.json()
    # Median gap is 1 day (not ~144 days), so projections start right after 2026-12-22
    assert [f["period"] for f in body["forecast"]] == ["2026-12-23", "2026-12-24", "2026-12-25"]
    assert any("Écart temporel important" in w for w in body["warnings"])


def test_auto_granularity_ignores_outlier_dates():
    from datetime import date
    from types import SimpleNamespace
    from app.services.analytics import auto_granularity

    rows = [SimpleNamespace(period_date=date(2015, 2, 17 + (i % 8))) for i in range(100)]
    rows.append(SimpleNamespace(period_date=date(2026, 12, 22)))
    assert auto_granularity(rows) == "day"


def test_forecast_warns_on_boundary_clamping(client, analyst_h):
    rows = [f"good {i},2026-05-0{i + 1},web,p1" for i in range(5)]
    rows += [f"bad {i},2026-05-06,web,p1" for i in range(5)]
    assert upload(client, analyst_h, csv_bytes(rows)).status_code == 201
    fc = client.get("/digital-twin/forecast", headers=analyst_h,
                    params={"granularity": "day", "horizon": 10})
    assert fc.status_code == 200, fc.text
    assert any("borne" in w for w in fc.json()["warnings"])


def test_alerts_insufficient_and_threshold(client, analyst_h):
    _seed(client, analyst_h)
    low = client.get("/digital-twin/alerts", headers=analyst_h).json()
    assert low["summary"]["info"] == 1
    assert low["alerts"][0]["type"] == "insufficient_volume"

    rows = ["bad review,2026-04-01,web,p1"] * 30 + ["good review,2026-04-01,app,p2"] * 30
    assert upload(client, analyst_h, csv_bytes(rows)).status_code == 201
    al = client.get("/digital-twin/alerts", headers=analyst_h,
                    params={"negative_threshold": 40, "z_threshold": 2.0, "min_volume": 10}).json()
    assert al["total_reviews"] >= 60
    assert any(a["type"] == "threshold" for a in al["alerts"])
    anomalies = [a for a in al["alerts"] if a["type"] == "segment_anomaly"]
    assert anomalies
    assert all("adjusted_p_value" in a["metrics"] for a in anomalies)


def test_simulate_reach_target_and_unreachable(client, analyst_h):
    rows = ["good x,2026-01-01,web,p"] * 5 + ["meh,2026-01-01,web,p"] * 2 + ["bad,2026-01-01,web,p"] * 3
    assert upload(client, analyst_h, csv_bytes(rows)).status_code == 201
    r = client.post("/digital-twin/simulate", headers=analyst_h,
                    json={"type": "reach_target", "label": "negatif", "target_pct": 50})
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["details"]["required_reviews"] == 4
    assert b["simulated"]["shares"]["negatif"] == 50.0

    r_down = client.post("/digital-twin/simulate", headers=analyst_h,
                         json={"type": "reach_target", "label": "negatif", "target_pct": 20})
    assert r_down.status_code == 201
    assert r_down.json()["details"]["direction"] == "down"

    r_bad = client.post("/digital-twin/simulate", headers=analyst_h,
                        json={"type": "reach_target", "label": "negatif", "target_pct": 100})
    assert r_bad.status_code == 422


def test_simulate_counterfactual_deterministic(app, client, analyst_h):
    from app.deps import get_predictor_loader
    from conftest import FakePredictor

    app.dependency_overrides[get_predictor_loader] = lambda: (lambda _version=None: FakePredictor())
    try:
        rows = [f"{'good' if i % 2 == 0 else 'bad'} item {i},2026-01-01,web,p" for i in range(40)]
        assert upload(client, analyst_h, csv_bytes(rows)).status_code == 201
        body = {"type": "model_counterfactual", "model_version": "fake-v1", "sample_size": 30}
        r1 = client.post("/digital-twin/simulate", headers=analyst_h, json=body)
        r2 = client.post("/digital-twin/simulate", headers=analyst_h, json=body)
        assert r1.status_code == 201 and r2.status_code == 201, r1.text
        b1, b2 = r1.json(), r2.json()
        assert b1["details"]["transitions"] == b2["details"]["transitions"]
        assert sum(sum(row.values()) for row in b1["details"]["transitions"].values()) == 30
    finally:
        app.dependency_overrides.pop(get_predictor_loader, None)


def test_simulate_inject_reviews_isolated(app, client, analyst_h):
    from app.deps import get_predictor_loader
    from conftest import FakePredictor

    app.dependency_overrides[get_predictor_loader] = lambda: (lambda _version=None: FakePredictor())
    try:
        _seed(client, analyst_h)
        before = client.get("/digital-twin/state", headers=analyst_h).json()
        r = client.post("/digital-twin/simulate", headers=analyst_h,
                        json={"type": "inject_reviews", "texts": ["good flight", "bad delay"]})
        assert r.status_code == 201, r.text
        b = r.json()
        assert b["details"]["injected"] == 2
        assert b["simulated"]["total"] == before["total"] + 2
        after = client.get("/digital-twin/state", headers=analyst_h).json()
        assert after["total"] == before["total"]
    finally:
        app.dependency_overrides.pop(get_predictor_loader, None)


def test_simulate_monte_carlo_reproducible(client, analyst_h):
    _seed(client, analyst_h)
    body = {"type": "monte_carlo", "batch_size": 50, "draws": 500, "negative_boost": 1.2, "threshold_pct": 40}
    r1 = client.post("/digital-twin/simulate", headers=analyst_h, json=body)
    r2 = client.post("/digital-twin/simulate", headers=analyst_h, json=body)
    assert r1.status_code == 201 and r2.status_code == 201
    d1, d2 = r1.json()["details"], r2.json()["details"]
    assert d1["prob_batch_negative_above_threshold"] == d2["prob_batch_negative_above_threshold"]
    assert 0.0 <= d1["prob_batch_negative_above_threshold"] <= 1.0
    assert 0.0 <= d1["prob_combined_negative_above_threshold"] <= 1.0


def test_scenarios_compare_rerun_delete_permissions(client, analyst_h, admin_h):
    _seed(client, analyst_h)
    s1 = client.post("/digital-twin/simulate", headers=analyst_h,
                     json={"type": "add_reviews", "label": "negatif", "percent": 10}).json()
    s2 = client.post("/digital-twin/simulate", headers=analyst_h,
                     json={"type": "shift_share", "from_label": "positif", "to_label": "negatif", "points": 5}).json()

    assert client.get("/digital-twin/scenarios/compare", headers=analyst_h,
                      params={"ids": str(s1["scenario_id"])}).status_code == 400
    cmp_r = client.get("/digital-twin/scenarios/compare", headers=analyst_h,
                       params={"ids": f"{s1['scenario_id']},{s2['scenario_id']}"})
    assert cmp_r.status_code == 200
    assert len(cmp_r.json()["scenarios"]) == 2

    rr = client.post(f"/digital-twin/scenarios/{s1['scenario_id']}/rerun", headers=analyst_h)
    assert rr.status_code == 201
    assert rr.json()["details"]["rerun_of"] == s1["scenario_id"]

    # Admin can delete analyst's scenario
    assert client.delete(f"/digital-twin/scenarios/{s2['scenario_id']}", headers=admin_h).status_code == 204
    # Analyst cannot delete admin-authored scenario
    s_admin = client.post("/digital-twin/simulate", headers=admin_h,
                          json={"type": "add_reviews", "label": "positif", "percent": 10}).json()
    assert client.delete(f"/digital-twin/scenarios/{s_admin['scenario_id']}", headers=analyst_h).status_code == 403
    assert client.delete(f"/digital-twin/scenarios/{s_admin['scenario_id']}", headers=admin_h).status_code == 204
