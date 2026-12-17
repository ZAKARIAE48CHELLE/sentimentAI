import json

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import config, deps
from app.db import get_db
from app.errors import ApiError
from app.models import User
from app.schemas import ERRORS, HealthOut, ModelInfoOut

router = APIRouter(tags=["misc"])


def _json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _model_loaded(version=None) -> bool:
    try:
        deps.load_predictor(version)
        return True
    except ApiError:
        return False


def _version_metrics(version: str) -> dict:
    metrics = _json(config.MODELS_DIR / version / "metrics.json")
    cm = _json(config.MODELS_DIR / version / "confusion_matrix.json")
    if cm:  # the UI reads metrics.confusion_matrix as {labels, matrix}
        metrics["confusion_matrix"] = {"labels": cm.get("labels", []), "matrix": cm.get("rows_true_cols_pred", [])}
    return metrics


@router.get("/models/info", response_model=ModelInfoOut, responses={k: ERRORS[k] for k in (401, 500)})
def models_info(_: User = Depends(deps.get_current_user)):
    active = _json(config.MODELS_DIR / "registry.json").get("active")
    cfg = _json(config.MODELS_DIR / active / "config.json") if active else {}
    metrics = _version_metrics(active) if active else {}
    versions = [{"version": v["version"], "classifier": v.get("classifier"), "trained_at": v.get("trained_at"),
                 "active": v["version"] == active, "loaded": _model_loaded(v["version"]), "metrics": _version_metrics(v["version"])}
                for v in config.registry().get("versions", [])]
    return {"active_version": active, "loaded": _model_loaded(), "labels": cfg.get("labels", list(config.LABELS)),
            "trained_at": cfg.get("trained_at"), "metrics": metrics, "versions": versions}


@router.get("/health", response_model=HealthOut)
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_state = "ok"
    except Exception:
        db_state = "error"
    return {"status": "ok", "model_loaded": _model_loaded(), "db": db_state}
