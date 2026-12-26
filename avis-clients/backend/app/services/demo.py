"""Optional demonstration data for an empty database (SEED_DEMO=1): real texts classified by the active model.
The city of each row is assigned at random for the demonstration; it is not where the text was written."""
import logging
import os
from pathlib import Path

from sqlalchemy import func, select

from app import config
from app.db import SessionLocal
from app.models import Review, User
from app.services import csv_import
from app.services.classifier import classify

log = logging.getLogger(__name__)


def seed_if_empty(load_predictor, store) -> int:
    if os.getenv("SEED_DEMO", "").lower() not in ("1", "true", "yes"):
        return 0
    path = Path(os.getenv("DEMO_CSV", str(config.REPO_DIR / "samples" / "reviews_cities.csv")))
    try:
        with SessionLocal() as db:
            if db.scalar(select(func.count(Review.id))):
                return 0
            items = [ok for line, raw in csv_import.parse_csv(path.read_bytes()) if (ok := csv_import.validate_row(line, raw)[0])]
            preds, ms = classify(load_predictor(None), [it["text"] for it in items])
            admin = db.scalar(select(User).where(User.username == "admin"))
            store(db, admin, "batch", path.name, items, preds, ms, [], len(items))
            return len(items)
    except Exception:  # demonstration data must never prevent the API from starting
        log.exception("demo seed failed")
        return 0
