"""Every test talks to the real backend, started once per run on a free port with a temporary SQLite database.

The backend's packages may live in another environment: set API_PYTHON to its interpreter.
"""
import os
import socket
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
ENTRY = HERE.parent / "streamlit_app.py"
PASSWORDS = {"admin": "admin-test-pass", "analyst": "analyst-test-pass"}
START_TIMEOUT_S = 40


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()
API = f"http://127.0.0.1:{PORT}"
os.environ["API_URL"] = API  # read when avis_ui.config is imported
sys.path.insert(0, str(HERE.parent))


@pytest.fixture(scope="session", autouse=True)
def api(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    env = {**os.environ, "DATABASE_URL": f"sqlite:///{(tmp / 'test.db').as_posix()}", "JWT_SECRET": "test-secret-not-for-prod-0123456789abcdef",
           "ADMIN_PASSWORD": PASSWORDS["admin"], "ANALYST_PASSWORD": PASSWORDS["analyst"], "PYTHONDONTWRITEBYTECODE": "1"}
    log = tmp / "api.log"
    with log.open("wb") as out:
        process = subprocess.Popen([os.getenv("API_PYTHON", sys.executable), str(HERE / "stub_api.py"), str(PORT)], env=env, stdout=out, stderr=out)
        try:
            _wait_until_up(process, log)
            yield API
        finally:
            process.terminate()
            process.wait(10)


def _wait_until_up(process: subprocess.Popen, log: Path) -> None:
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        try:
            if requests.get(f"{API}/health", timeout=1).ok:
                return
        except requests.RequestException:
            time.sleep(0.2)
    pytest.exit(f"The test API did not start:\n{log.read_text(errors='replace')}", 1)


def auth(username: str) -> dict:
    r = requests.post(f"{API}/auth/login", json={"username": username, "password": PASSWORDS[username]}, timeout=20)
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def many_days_csv(days: int = 14, per_day: int = 40) -> bytes:
    """Negatives rise slowly, and the last day is clearly worse: enough for a forecast and an alert."""
    rows = ["text,date,source,product"]
    for d in range(days):
        day = date(2026, 1, 1) + timedelta(days=d)
        negatives = per_day - 2 if d == days - 1 else 6 + d // 2
        for i in range(per_day):
            text = "service nul" if i < negatives else "super produit" if i < negatives + (per_day - negatives) // 2 else "colis reçu"
            rows.append(f"{text} {d}-{i},{day},{'web' if i % 2 else 'twitter'},{'A' if i % 3 else 'B'}")
    return ("\n".join(rows) + "\n").encode()


@pytest.fixture(scope="session")
def seeded(api):
    """560 reviews imported by the analyst."""
    r = requests.post(f"{API}/sentiment/batch", headers=auth("analyst"), files={"file": ("seed.csv", many_days_csv(), "text/csv")}, timeout=60)
    r.raise_for_status()
    return r.json()


def sign_in(at: AppTest, username: str, password: str) -> AppTest:
    at.text_input[0].set_value(username)
    at.text_input[1].set_value(password)
    return at.form_submit_button[0].click().run()


def open_page(username: str, page: str, **query) -> AppTest:
    at = AppTest.from_file(str(ENTRY), default_timeout=30).run()
    sign_in(at, username, PASSWORDS[username])
    at.switch_page(f"app_pages/{page}.py")
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    ok(at)
    return at


def ok(at: AppTest) -> AppTest:
    """No crash and no error box."""
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def press(at: AppTest, label: str) -> AppTest:
    return next(b for b in at.button if b.label == label).click().run()


def field(items, label: str):
    return next(w for w in items if w.label == label)


def metrics(at: AppTest) -> dict:
    return {m.label: m.value for m in at.metric}


def page_text(at: AppTest) -> str:
    return "\n".join(str(e.value) for group in (at.markdown, at.caption, at.subheader, at.success, at.warning, at.info, at.error) for e in group)
