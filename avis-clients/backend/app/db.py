from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app import config


class Base(DeclarativeBase):
    pass


_kw = {"connect_args": {"check_same_thread": False}} if config.DATABASE_URL.startswith("sqlite") else {"pool_pre_ping": True}
engine = create_engine(config.DATABASE_URL, **_kw)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
_initialized = False


def _ensure_columns(eng=None) -> None:
    """create_all never alters existing tables: add columns introduced after a database was first created."""
    from sqlalchemy import inspect, text

    eng = eng or engine
    insp = inspect(eng)
    if "twin_scenarios" in insp.get_table_names() and "details" not in {c["name"] for c in insp.get_columns("twin_scenarios")}:
        with eng.begin() as conn:
            conn.execute(text("ALTER TABLE twin_scenarios ADD COLUMN details JSON"))
    if "reviews" in insp.get_table_names() and "city" not in {c["name"] for c in insp.get_columns("reviews")}:
        with eng.begin() as conn:
            conn.execute(text("ALTER TABLE reviews ADD COLUMN city VARCHAR(100)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_reviews_city ON reviews (city)"))


def init_db() -> None:
    """create_all + seed users; idempotent, also runs without lifespan (plain TestClient)."""
    global _initialized
    if _initialized:
        return
    from app import models, security  # noqa: F401  (register tables)

    Base.metadata.create_all(engine)
    _ensure_columns()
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
