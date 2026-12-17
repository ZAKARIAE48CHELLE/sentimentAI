from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from app import config


def hash_password(pwd: str) -> str:
    return bcrypt.hashpw(pwd.encode()[:72], bcrypt.gensalt()).decode()


def verify_password(pwd: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pwd.encode()[:72], hashed.encode())
    except ValueError:
        return False


def create_token(user_id: int, username: str, role: str) -> str:
    exp = datetime.now(timezone.utc) + timedelta(hours=config.JWT_EXPIRE_HOURS)
    return jwt.encode({"sub": str(user_id), "username": username, "role": role, "exp": exp}, config.JWT_SECRET, config.JWT_ALGORITHM)


def decode_token(token: str) -> dict:
    return jwt.decode(token, config.JWT_SECRET, algorithms=[config.JWT_ALGORITHM])  # raises jwt.PyJWTError
