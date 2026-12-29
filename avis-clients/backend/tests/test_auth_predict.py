from conftest import BrokenPredictor, LABELS


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_login_bad_creds_401(client):
    r = client.post("/auth/login", json={"username": "admin", "password": "wrong"})
    assert r.status_code == 401
    assert "detail" in r.json() and "code" in r.json()


def test_me(client, analyst_h):
    r = client.get("/auth/me", headers=analyst_h)
    assert r.status_code == 200 and r.json()["role"] == "analyst"


def test_invalid_token_401(client):
    r = client.get("/auth/me", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_predict_requires_auth(client):
    assert client.post("/sentiment/predict", json={"text": "good"}).status_code == 401


def _predict(client, h, text):
    r = client.post("/sentiment/predict", headers=h, json={"text": text, "source": "web"})
    assert r.status_code == 200, r.text
    return r.json()


def _check_shape(body):
    for k in ("id", "job_id", "label", "scores", "confidence", "low_confidence",
              "model_version", "predicted_at", "inference_ms"):
        assert k in body, k
    assert set(body["scores"]) == set(LABELS)
    assert abs(sum(body["scores"].values()) - 1) < 1e-6
    assert body["confidence"] == max(body["scores"].values())
    assert body["low_confidence"] == (body["confidence"] < 0.55)


def test_t1_positive_shape(client, analyst_h):
    b = _predict(client, analyst_h, "Great product, excellent service")
    _check_shape(b)
    assert b["label"] == "positif" and b["model_version"] == "fake-v0"


def test_t2_negative_shape(client, analyst_h):
    assert _predict(client, analyst_h, "terrible, bad quality")["label"] == "negatif"


def test_t3_neutral_shape(client, analyst_h):
    assert _predict(client, analyst_h, "the package arrived on tuesday")["label"] == "neutre"


def test_predict_empty_text_422(client, analyst_h):
    r = client.post("/sentiment/predict", headers=analyst_h, json={"text": "   "})
    assert r.status_code == 422


def test_predict_too_long_422(client, analyst_h):
    r = client.post("/sentiment/predict", headers=analyst_h, json={"text": "a" * 5001})
    assert r.status_code == 422


def test_predict_long_source_422(client, analyst_h):
    r = client.post("/sentiment/predict", headers=analyst_h, json={"text": "ok", "source": "s" * 101})
    assert r.status_code == 422


def test_predict_model_unavailable_503(app, client, analyst_h):
    from app.deps import get_predictor
    app.dependency_overrides[get_predictor] = lambda: BrokenPredictor()
    r = client.post("/sentiment/predict", headers=analyst_h, json={"text": "good"})
    assert r.status_code == 503
    assert "code" in r.json()


def test_models_info(client, analyst_h):
    r = client.get("/models/info", headers=analyst_h)
    assert r.status_code == 200
    assert {"active_version", "loaded", "labels", "trained_at", "metrics"} <= set(r.json())


def test_active_model_env_overrides_registry(client, analyst_h, monkeypatch):
    monkeypatch.setenv("ACTIVE_MODEL", "sentiment-v4")
    r = client.get("/models/info", headers=analyst_h)
    assert r.json()["active_version"] == "sentiment-v4"
    assert [v["version"] for v in r.json()["versions"] if v["active"]] == ["sentiment-v4"]
