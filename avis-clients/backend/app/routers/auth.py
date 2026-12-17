from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user
from app.errors import ApiError
from app.models import User
from app.schemas import ERRORS, LoginIn, MeOut, TokenOut
from app.security import create_token, verify_password

router = APIRouter(prefix="/auth", tags=["auth"], responses={k: ERRORS[k] for k in (401, 422, 500)})


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, db: Session = Depends(get_db)):
    user = db.query(User).filter_by(username=body.username).first()
    if not user or not user.is_active or not verify_password(body.password, user.password_hash):
        raise ApiError(401, "Identifiants invalides", "INVALID_CREDENTIALS")
    return TokenOut(access_token=create_token(user.id, user.username, user.role), role=user.role, username=user.username)


@router.get("/me", response_model=MeOut)
def me(user: User = Depends(get_current_user)):
    return MeOut(id=user.id, username=user.username, role=user.role)
