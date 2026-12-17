from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import require_role
from app.errors import ApiError
from app.models import User
from app.schemas import ERRORS, UserCreate, UserOut, UserPatch
from app.security import hash_password

router = APIRouter(prefix="/admin/users", tags=["admin"], responses={k: ERRORS[k] for k in (401, 403, 422, 500)})
admin_only = require_role("admin")


@router.get("", response_model=list[UserOut])
def list_users(_: User = Depends(admin_only), db: Session = Depends(get_db)):
    return db.query(User).order_by(User.id).all()


@router.post("", status_code=201, response_model=UserOut, responses={400: ERRORS[400]})
def create_user(body: UserCreate, _: User = Depends(admin_only), db: Session = Depends(get_db)):
    if db.query(User).filter_by(username=body.username).first():
        raise ApiError(400, "Nom d'utilisateur déjà pris", "USERNAME_TAKEN")
    u = User(username=body.username, password_hash=hash_password(body.password), role=body.role)
    db.add(u)
    db.commit()
    return u


@router.patch("/{user_id}", response_model=UserOut, responses={400: ERRORS[400], 404: ERRORS[404]})
def patch_user(user_id: int, body: UserPatch, me: User = Depends(admin_only), db: Session = Depends(get_db)):
    u = db.get(User, user_id)
    if not u:
        raise ApiError(404, "Utilisateur introuvable", "NOT_FOUND")
    if u.id == me.id and not body.is_active:
        raise ApiError(400, "Un administrateur ne peut pas se désactiver lui-même", "SELF_DEACTIVATION")
    u.is_active = body.is_active
    db.commit()
    return u
