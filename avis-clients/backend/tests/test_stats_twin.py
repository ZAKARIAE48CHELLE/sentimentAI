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
