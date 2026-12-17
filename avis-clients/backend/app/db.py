from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app import config


class Base(DeclarativeBase):
    pass


_kw = {"connect_args": {"check_same_thread": False}} if config.DATABASE_URL.startswith("sqlite") else {"pool_pre_ping": True}
engine = create_engine(config.DATABASE_URL, **_kw)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
_initialized = False


def init_db() -> None:
    """create_all + seed users; idempotent, also runs without lifespan (plain TestClient)."""
    global _initialized
    if _initialized:
        return
    from app import models, security  # noqa: F401  (register tables)

    Base.metadata.create_all(engine)
    with SessionLocal() as s:
        for name, pwd, role in (("admin", config.ADMIN_PASSWORD, "admin"), ("analyst", config.ANALYST_PASSWORD, "analyst")):
            if not s.query(models.User).filter_by(username=name).first():
                s.add(models.User(username=name, password_hash=security.hash_password(pwd), role=role))
        s.commit()
    _initialized = True


def get_db():
    init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
