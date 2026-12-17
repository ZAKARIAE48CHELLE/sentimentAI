"""Unified error body {"detail","code","errors"?} for every non-2xx."""
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("avis.api")

CODES = {400: "BAD_REQUEST", 401: "UNAUTHORIZED", 403: "FORBIDDEN", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED",
         413: "PAYLOAD_TOO_LARGE", 422: "VALIDATION_ERROR", 500: "INTERNAL_ERROR", 503: "MODEL_UNAVAILABLE"}


class ApiError(Exception):
    def __init__(self, status: int, detail: str, code: str | None = None, errors: list | None = None, headers: dict | None = None):
        self.status, self.detail, self.code, self.errors, self.headers = status, detail, code or CODES.get(status, "ERROR"), errors, headers


def body(detail, code, errors=None) -> dict:
    out = {"detail": detail, "code": code}
    if errors is not None:
        out["errors"] = errors
    return out


def install(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api(_: Request, e: ApiError):
        return JSONResponse(body(e.detail, e.code, e.errors), status_code=e.status, headers=e.headers)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, e: StarletteHTTPException):
        return JSONResponse(body(str(e.detail), CODES.get(e.status_code, "ERROR")), status_code=e.status_code, headers=getattr(e, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _val(_: Request, e: RequestValidationError):
        # drop "input"/"ctx": they may echo review text back
        errs = [{"loc": list(x.get("loc", [])), "msg": x.get("msg"), "type": x.get("type")} for x in e.errors()]
        return JSONResponse(body("Requête invalide", "VALIDATION_ERROR", errs), status_code=422)

    @app.exception_handler(Exception)
    async def _any(request: Request, e: Exception):
        log.error("unhandled %s on %s %s", type(e).__name__, request.method, request.url.path)
        return JSONResponse(body("Erreur interne du serveur", "INTERNAL_ERROR"), status_code=500)
