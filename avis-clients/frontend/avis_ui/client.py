"""HTTP client for the FastAPI backend. No Streamlit here, so it can be tested alone."""
import requests

from avis_ui.config import API_URL, CONNECT_TIMEOUT_S, READ_TIMEOUT_S


class ApiError(Exception):
    """Any failed call. `status` is 0 when the server could not be reached."""

    def __init__(self, status: int, body=None):
        body = body if isinstance(body, dict) else {}
        detail = body.get("detail") if isinstance(body.get("detail"), str) else None
        if status == 503:
            message = "Service NLP indisponible" + (f" : {detail}" if detail else "")
        else:
            message = detail or f"Erreur {status}"
        super().__init__(message)
        self.status = status
        self.errors = body.get("errors") if isinstance(body.get("errors"), list) else []


def clean_params(params: dict | None) -> dict:
    """Drop empty filters: the API expects a missing parameter, not an empty one."""
    return {k: v for k, v in (params or {}).items() if v is not None and v != "" and v is not False}


def request(method: str, path: str, token: str | None = None, *, params=None, json=None, files=None) -> requests.Response:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        res = requests.request(method, API_URL + path, headers=headers, params=clean_params(params), json=json, files=files,
                               timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S))
    except requests.Timeout as e:
        raise ApiError(0, {"detail": "Le serveur met trop de temps à répondre"}) from e
    except requests.RequestException as e:
        raise ApiError(0, {"detail": "Serveur injoignable"}) from e
    if res.ok:
        return res
    try:
        body = res.json()
    except ValueError:
        body = None
    raise ApiError(res.status_code, body)
