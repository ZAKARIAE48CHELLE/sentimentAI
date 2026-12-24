"""Signed-in user and authenticated API calls. The token stays on the Streamlit server, never in the browser."""
import streamlit as st

from avis_ui.client import ApiError, request

EXPIRED = "Votre session a expiré. Reconnectez-vous."


def current_user() -> dict | None:
    return st.session_state.get("user")


def is_admin() -> bool:
    return (current_user() or {}).get("role") == "admin"


def login(username: str, password: str) -> None:
    token = request("POST", "/auth/login", json={"username": username, "password": password}).json()["access_token"]
    user = request("GET", "/auth/me", token).json()
    st.session_state.clear()  # nothing from a previous user may survive
    st.session_state["token"] = token
    st.session_state["user"] = user


def logout(notice: str | None = None) -> None:
    st.session_state.clear()
    if notice:
        st.session_state["login_notice"] = notice


def _leave_if_expired(e: ApiError) -> None:
    """An expired or revoked session goes back to the login page."""
    if e.status == 401:
        logout(EXPIRED)
        st.rerun()


def _send(method: str, path: str, **kwargs):
    try:
        return request(method, path, st.session_state.get("token"), **kwargs)
    except ApiError as e:
        _leave_if_expired(e)
        raise


def call(method: str, path: str, **kwargs):
    """Authenticated call returning the JSON body (None on 204)."""
    res = _send(method, path, **kwargs)
    return None if res.status_code == 204 else res.json()


def fetch_bytes(path: str, **kwargs) -> bytes:
    return _send("GET", path, **kwargs).content


@st.cache_data(ttl="60s", show_spinner=False)
def _models_info(username: str, _token: str) -> dict:
    return request("GET", "/models/info", _token).json()


def models_info() -> dict:
    """Registered model versions. Cached briefly: the API retries every missing model on each call."""
    try:
        return _models_info(current_user()["username"], st.session_state["token"])
    except ApiError as e:
        _leave_if_expired(e)
        raise
