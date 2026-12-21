import csv
import io

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user, require_role
from app.errors import ApiError
from app.models import Feedback, Prediction, Review, User, utcnow
from app.schemas import ERRORS, Label

router = APIRouter(prefix="/sentiment/feedback", tags=["feedback"], responses={k: ERRORS[k] for k in (401, 422, 500)})


class FeedbackIn(BaseModel):
    review_id: int
    label: Label


class FeedbackOut(BaseModel):
    review_id: int
    predicted_label: Label
    corrected_label: Label
    model_version: str
    changed: bool


class FeedbackStats(BaseModel):
    total: int
    disagreements: int
    by_model: dict[str, dict[str, int]]  # model_version -> {"corrections": n, "disagreements": n}
    by_corrected_label: dict[str, int]


@router.post("", status_code=201, response_model=FeedbackOut, responses={403: ERRORS[403], 404: ERRORS[404]})
def submit(body: FeedbackIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Record the right class for a review you own (administrators: any review). A new correction replaces the previous one."""
    row = db.execute(select(Review, Prediction).join(Prediction, Prediction.review_id == Review.id).where(Review.id == body.review_id)).first()
    if row is None:
        raise ApiError(404, "Avis introuvable", "NOT_FOUND")
    review, pred = row
    if review.user_id != user.id and user.role != "admin":
        raise ApiError(403, "Vous ne pouvez corriger que vos propres avis", "FORBIDDEN")
    fb = db.execute(select(Feedback).where(Feedback.review_id == review.id)).scalar_one_or_none()
    if fb is None:
        fb = Feedback(review_id=review.id, user_id=user.id, predicted_label=pred.label, corrected_label=body.label, model_version=pred.model_version)
        db.add(fb)
    else:
        fb.user_id, fb.corrected_label, fb.created_at = user.id, body.label, utcnow()
    db.commit()
    return {"review_id": review.id, "predicted_label": pred.label, "corrected_label": body.label,
            "model_version": pred.model_version, "changed": pred.label != body.label}


@router.get("/stats", response_model=FeedbackStats)
def stats(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """How often users disagree with each model: a live, real-world error signal."""
    rows = db.execute(select(Feedback.model_version, Feedback.predicted_label, Feedback.corrected_label)).all()
    by_model: dict[str, dict[str, int]] = {}
    by_label: dict[str, int] = {}
    for v, p, c in rows:
        m = by_model.setdefault(v, {"corrections": 0, "disagreements": 0})
        m["corrections"] += 1
        m["disagreements"] += p != c
        by_label[c] = by_label.get(c, 0) + 1
    return {"total": len(rows), "disagreements": sum(m["disagreements"] for m in by_model.values()), "by_model": by_model, "by_corrected_label": by_label}


@router.get("/export", responses={403: ERRORS[403]})
def export(_: User = Depends(require_role("admin")), db: Session = Depends(get_db)):
    """CSV (text,label,model_version) of corrected reviews: save it as feedback_export.csv next to models/ and run nlp/train_v2.py."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["text", "label", "model_version"])
    for text, label, version in db.execute(select(Review.text, Feedback.corrected_label, Feedback.model_version).join(Feedback, Feedback.review_id == Review.id)).all():
        w.writerow([text, label, version])
    return Response(out.getvalue(), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="feedback_export.csv"'})
