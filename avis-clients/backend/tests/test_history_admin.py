import os

from conftest import login


def _predict(client, h, text="good"):
    return client.post("/sentiment/predict", headers=h, json={"text": text}).json()


def test_t8_no_token_401(client):
    assert client.get("/history").status_code == 401
    assert client.get("/history/export").status_code == 401


def test_t8_analyst_scope_all_403(client, analyst_h):
    assert client.get("/history", headers=analyst_h, params={"scope": "all"}).status_code == 403
    assert client.get("/history/export", headers=analyst_h, params={"scope": "all"}).status_code == 403


def test_t8_analyst_other_user_403(client, analyst_h, admin_h):
    admin_id = client.get("/auth/me", headers=admin_h).json()["id"]
    assert client.get("/history", headers=analyst_h, params={"user_id": admin_id}).status_code == 403


def test_history_scoping_and_pagination(client, analyst_h, admin_h):
    for i in range(3):
        _predict(client, analyst_h, f"good {i}")
    _predict(client, admin_h, "bad admin")
    mine = client.get("/history", headers=analyst_h, params={"page_size": 2}).json()
    assert mine["total"] == 3 and len(mine["items"]) == 2 and mine["page"] == 1
    assert mine["items"][0]["text"] == "good 2"  # newest first
    allr = client.get("/history", headers=admin_h, params={"scope": "all"}).json()
    assert allr["total"] == 4
    assert client.get("/history", headers=analyst_h, params={"page_size": 101}).status_code == 422


def test_other_users_job_403(client, analyst_h, admin_h):
    job = _predict(client, admin_h)["job_id"]
    assert client.get(f"/history/jobs/{job}", headers=analyst_h).status_code == 403
    assert client.get(f"/history/jobs/{job}", headers=admin_h).status_code == 200


def test_export_csv(client, analyst_h):
    _predict(client, analyst_h, "good export")
    r = client.get("/history/export", headers=analyst_h, params={"format": "csv"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers.get("content-disposition", "")
    lines = r.text.strip().splitlines()
    assert len(lines) == 2 and "good export" in lines[1]


def test_admin_users_forbidden_for_analyst(client, analyst_h):
    assert client.get("/admin/users", headers=analyst_h).status_code == 403
    r = client.post("/admin/users", headers=analyst_h,
                    json={"username": "x", "password": "12345678", "role": "analyst"})
    assert r.status_code == 403


def test_admin_user_lifecycle(client, admin_h):
    r = client.post("/admin/users", headers=admin_h,
                    json={"username": "bob", "password": "bob-pass-123", "role": "analyst"})
    assert r.status_code == 201, r.text
    uid = r.json()["id"]
    assert "bob" in str(client.get("/admin/users", headers=admin_h).json())
    login(client, "bob", "bob-pass-123")
    assert client.patch(f"/admin/users/{uid}", headers=admin_h,
                        json={"is_active": False}).status_code == 200
    r = client.post("/auth/login", json={"username": "bob", "password": "bob-pass-123"})
    assert r.status_code == 401
    assert client.patch("/admin/users/999999", headers=admin_h,
                        json={"is_active": False}).status_code == 404


def test_admin_short_password_422(client, admin_h):
    r = client.post("/admin/users", headers=admin_h,
                    json={"username": "c", "password": "short", "role": "analyst"})
    assert r.status_code == 422
