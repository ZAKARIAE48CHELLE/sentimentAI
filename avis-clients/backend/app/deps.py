import sys
import threading

import jwt
from fastapi import Depends, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app import config
from app.db import get_db
from app.errors import ApiError
from app.models import User
from app.security import decode_token

_bearer = HTTPBearer(auto_error=False)
_predictors: dict = {}  # version ('' = active) -> SentimentPredictor
_lock = threading.Lock()


def load_predictor(version: str | None = None):
    """Returns the cached SentimentPredictor for `version` (None = registry "active"), or raises ApiError."""
    key = version or ""
    if key in _predictors:
        return _predictors[key]
    if version is not None and version not in config.available_versions():
        raise ApiError(404, f"Version de modèle inconnue : {version}", "MODEL_NOT_FOUND")
    with _lock:
        if key not in _predictors:
            try:
                if str(config.AVIS_NLP_PATH) not in sys.path:
                    sys.path.insert(0, str(config.AVIS_NLP_PATH))
                from avis_nlp.predictor import SentimentPredictor

                _predictors[key] = SentimentPredictor(config.MODELS_DIR, version or config.active_version())
            except Exception as e:  # ImportError, ModelUnavailable, corrupt file...
                raise ApiError(503, f"Modèle indisponible ({type(e).__name__})", "MODEL_UNAVAILABLE") from e
    return _predictors[key]


def get_predictor(model_version: str | None = Query(None, max_length=50, description="Version de modèle (défaut : version active)")):
    return load_predictor(model_version)


def get_predictor_loader():
    """The function that returns a predictor for a given model version (overridable in tests)."""
    return load_predictor


def get_current_user(cred: HTTPAuthorizationCredentials | None = Depends(_bearer), db: Session = Depends(get_db)) -> User:
    if cred is None:
        raise ApiError(401, "Authentification requise", "UNAUTHORIZED", headers={"WWW-Authenticate": "Bearer"})
    try:
        uid = int(decode_token(cred.credentials)["sub"])
    except jwt.ExpiredSignatureError:
        raise ApiError(401, "Jeton expiré", "TOKEN_EXPIRED", headers={"WWW-Authenticate": "Bearer"})
    except (jwt.PyJWTError, KeyError, ValueError):
        raise ApiError(401, "Jeton invalide", "INVALID_TOKEN", headers={"WWW-Authenticate": "Bearer"})
    user = db.get(User, uid)
    if user is None or not user.is_active:
        raise ApiError(401, "Utilisateur inconnu ou désactivé", "INVALID_TOKEN", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_role(*roles: str):
    def dep(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise ApiError(403, "Droits insuffisants", "FORBIDDEN")
        return user

    return dep
