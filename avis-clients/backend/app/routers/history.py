import csv
import io
from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user
from app.errors import ApiError
from app.models import ImportJob, Prediction, Review, User
from app.schemas import ERRORS, HistoryPage, JobOut, Label
from app.services.analytics import UNKNOWN

router = APIRouter(prefix="/history", tags=["history"], responses={k: ERRORS[k] for k in (400, 401, 403, 422, 500)})
EXPORT_CAP = 100_000


class Filters:
    def __init__(self, scope: Literal["mine", "all"] = "mine", user_id: int | None = None, label: Label | None = None,
                 source: str | None = Query(None, max_length=100), date_from: date | None = None, date_to: date | None = None,
                 job_id: str | None = Query(None, max_length=36)):
        self.scope, self.user_id, self.label, self.source, self.date_from, self.date_to, self.job_id = scope, user_id, label, source, date_from, date_to, job_id


def _query(f: Filters, user: User):
    """Server-side scoping: analysts only ever see their own rows."""
    if user.role != "admin" and (f.scope == "all" or (f.user_id is not None and f.user_id != user.id)):
        raise ApiError(403, "Seul un administrateur peut consulter l'historique des autres utilisateurs", "FORBIDDEN")
    if f.date_from and f.date_to and f.date_from > f.date_to:
        raise ApiError(400, "date_from doit être <= date_to", "BAD_DATE_RANGE")
    q = select(Review, Prediction, User.username).join(Prediction, Prediction.review_id == Review.id).join(User, User.id == Review.user_id)
    if f.user_id is not None:
        q = q.where(Review.user_id == f.user_id)
    elif f.scope == "mine":
        q = q.where(Review.user_id == user.id)
    if f.label:
        q = q.where(Prediction.label == f.label)
    if f.source:
        q = q.where(Review.source.is_(None) if f.source == UNKNOWN else Review.source == f.source)
    if f.date_from:
        q = q.where(Review.period_date >= f.date_from)
    if f.date_to:
        q = q.where(Review.period_date <= f.date_to)
    if f.job_id:
        q = q.where(Review.job_id == f.job_id)
    return q


def _item(r: Review, p: Prediction, username: str) -> dict:
    return {"id": r.id, "job_id": r.job_id, "user": username, "text": r.text, "source": r.source, "product": r.product,
            "period_date": r.period_date, "label": p.label,
            "scores": {"positif": p.score_positif, "neutre": p.score_neutre, "negatif": p.score_negatif},
            "confidence": p.confidence, "low_confidence": p.low_confidence, "model_version": p.model_version, "predicted_at": p.predicted_at}


@router.get("", response_model=HistoryPage)
def history(f: Filters = Depends(), page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100),
            user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = _query(f, user)
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.execute(q.order_by(Prediction.predicted_at.desc(), Review.id.desc()).offset((page - 1) * page_size).limit(page_size)).all()
    return {"items": [_item(*r) for r in rows], "page": page, "page_size": page_size, "total": total}


def _cell(v):
    s = "" if v is None else str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s  # CSV formula-injection guard


@router.get("/export", response_class=Response, responses={200: {"content": {"text/csv": {}}, "description": "CSV"}})
def export(f: Filters = Depends(), format: Literal["csv"] = "csv", user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.execute(_query(f, user).order_by(Prediction.predicted_at.desc(), Review.id.desc()).limit(EXPORT_CAP)).all()
    cols = ["id", "job_id", "user", "text", "source", "product", "period_date", "label", "score_positif", "score_neutre",
            "score_negatif", "confidence", "low_confidence", "model_version", "predicted_at"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    for r in rows:
        it = _item(*r)
        s = it.pop("scores")
        it.update(score_positif=s["positif"], score_neutre=s["neutre"], score_negatif=s["negatif"])
        w.writerow([_cell(it[c]) for c in cols])
    return Response("﻿" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="historique.csv"'})


@router.get("/jobs/{job_id}", response_model=JobOut, responses={404: ERRORS[404]})
def job(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    j = db.get(ImportJob, job_id)
    if not j:
        raise ApiError(404, "Import introuvable", "NOT_FOUND")
    if j.user_id != user.id and user.role != "admin":
        raise ApiError(403, "Cet import appartient à un autre utilisateur", "FORBIDDEN")
    return {"job_id": j.id, "user": db.get(User, j.user_id).username, **{k: getattr(j, k) for k in (
        "kind", "filename", "total_rows", "valid_rows", "invalid_rows", "errors", "model_version", "duration_ms", "created_at")}}
