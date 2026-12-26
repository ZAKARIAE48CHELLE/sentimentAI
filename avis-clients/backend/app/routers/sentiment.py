from datetime import date

from fastapi import APIRouter, Depends, Query, Request, UploadFile
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app import config
from app.db import get_db
from app.deps import get_current_user, get_predictor, load_predictor
from app.errors import ApiError
from app.models import ImportJob, Prediction, Review, User, utcnow
from app.schemas import ERRORS, BatchJsonIn, CompareIn, CompareOut, BatchOut, Label, PredictIn, PredictOut, StatisticsOut
from app.services import analytics, csv_import, twin
from app.services.classifier import classify
from app.services.geo import canonical_city

router = APIRouter(prefix="/sentiment", tags=["sentiment"])


def _store(db: Session, user: User, kind: str, filename, items: list[dict], preds: list[dict], ms: float,
           errors: list[dict], total: int) -> tuple[ImportJob, list[Review], list[Prediction]]:
    version = preds[0]["model_version"]
    now = utcnow()
    job = ImportJob(user_id=user.id, kind=kind, filename=filename, total_rows=total, valid_rows=len(items),
                    invalid_rows=len({e["line"] for e in errors}), errors=errors, model_version=version, duration_ms=ms)
    db.add(job)
    db.flush()
    reviews = [Review(job_id=job.id, user_id=user.id, external_id=it.get("external_id"), text=it["text"], source=it.get("source"),
                      product=it.get("product"), city=canonical_city(it.get("city")), period_date=it.get("period_date") or now.date()) for it in items]
    db.add_all(reviews)
    db.flush()
    rows = [Prediction(review_id=r.id, label=p["label"], score_positif=p["scores"]["positif"], score_neutre=p["scores"]["neutre"],
                       score_negatif=p["scores"]["negatif"], confidence=p["confidence"], low_confidence=p["low_confidence"],
                       model_version=version, predicted_at=now) for r, p in zip(reviews, preds)]
    db.add_all(rows)
    db.flush()
    twin.write_snapshot(db, job.id)  # observed twin refreshed after each validated import/predict
    db.commit()
    return job, reviews, rows


@router.post("/predict", response_model=PredictOut, responses={k: ERRORS[k] for k in (401, 422, 500, 503)})
def predict(body: PredictIn, user: User = Depends(get_current_user), predictor=Depends(get_predictor), db: Session = Depends(get_db)):
    preds, ms = classify(predictor, [body.text])
    _, reviews, rows = _store(db, user, "single", None, [body.model_dump()], preds, ms, [], 1)
    p, r = preds[0], rows[0]
    return PredictOut(id=reviews[0].id, job_id=reviews[0].job_id, label=p["label"], scores=p["scores"], confidence=p["confidence"],
                      low_confidence=p["low_confidence"], model_version=p["model_version"], predicted_at=r.predicted_at, inference_ms=ms)


@router.post("/compare", response_model=CompareOut, responses={k: ERRORS[k] for k in (401, 422, 500)})
def compare(body: CompareIn, _: User = Depends(get_current_user)):
    """Runs one review through every registered model, side by side. Read-only: nothing is stored
    (history/statistics keep one prediction per review, made with the model chosen at classification)."""
    results = []
    for v in config.registry().get("versions", []):
        item = {"model_version": v["version"], "classifier": v.get("classifier"),
                "test_macro_f1": _test_macro_f1(v["version"])}
        try:
            preds, ms = classify(load_predictor(v["version"]), [body.text])
            item.update({k: preds[0][k] for k in ("label", "scores", "confidence", "low_confidence")}, inference_ms=ms)
        except ApiError as e:  # one broken model must not hide the others
            item["error"] = e.detail
        results.append(item)
    labels = {r["label"] for r in results if r.get("label")}
    return {"text_length": len(body.text), "agreement": len(labels) == 1, "results": results}


def _test_macro_f1(version: str):
    import json
    try:
        return json.loads((config.MODELS_DIR / version / "metrics.json").read_text(encoding="utf-8")).get("macro_f1")
    except (OSError, ValueError):
        return None


_BATCH_DOC = {"requestBody": {"required": True, "content": {
    "multipart/form-data": {"schema": {"type": "object", "required": ["file"],
                                       "properties": {"file": {"type": "string", "format": "binary",
                                                               "description": "CSV UTF-8, en-tête avec colonne text; id,date,source,product optionnels"}}}},
    "application/json": {"schema": BatchJsonIn.model_json_schema(ref_template="#/components/schemas/{model}"),
                         "example": BatchJsonIn.model_config["json_schema_extra"]["examples"][0]}}}}


@router.post("/batch", status_code=201, response_model=BatchOut, openapi_extra=_BATCH_DOC,
             responses={k: ERRORS[k] for k in (400, 401, 413, 422, 500, 503)})
async def batch(request: Request, user: User = Depends(get_current_user), predictor=Depends(get_predictor), db: Session = Depends(get_db)):
    ctype = request.headers.get("content-type", "")
    clen = request.headers.get("content-length")
    if clen and clen.isdigit() and int(clen) > config.MAX_UPLOAD_BYTES + 64 * 1024:  # multipart overhead slack
        raise ApiError(413, f"Requête trop volumineuse (max {config.MAX_UPLOAD_BYTES} octets)", "FILE_TOO_LARGE")
    filename = None
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        file = form.get("file")
        if "reviews" in form:
            raise ApiError(400, "Envoyer soit un fichier, soit du JSON, pas les deux", "AMBIGUOUS_INPUT")
        if file is None or isinstance(file, str):
            raise ApiError(422, "Champ 'file' manquant", "MISSING_FILE")
        filename = file.filename
        if filename and not filename.lower().endswith((".csv", ".txt")):
            raise ApiError(400, "Le fichier doit être un CSV", "NOT_CSV")
        raw_rows = csv_import.parse_csv(await csv_import.read_limited(file))
    elif ctype.startswith("application/json"):
        try:
            body = BatchJsonIn.model_validate_json(await request.body())
        except ValidationError as e:
            raise ApiError(422, "JSON invalide", "VALIDATION_ERROR", errors=[{"loc": list(x["loc"]), "msg": x["msg"]} for x in e.errors()])
        if len(body.reviews) > config.MAX_BATCH_ROWS:
            raise ApiError(413, f"Trop d'avis (max {config.MAX_BATCH_ROWS})", "TOO_MANY_ROWS")
        raw_rows = [(i + 1, r) for i, r in enumerate(body.reviews)]  # "line" = 1-based item index for JSON
    else:
        raise ApiError(400, "Content-Type attendu : multipart/form-data (file) ou application/json", "BAD_CONTENT_TYPE")

    items, errors = [], []
    for line, raw in raw_rows:
        ok, errs = csv_import.validate_row(line, raw)
        if ok:
            items.append(ok)
        errors.extend(errs)
    if not items:
        raise ApiError(422, "Aucune ligne valide", "NO_VALID_ROWS", errors=errors)
    preds, ms = classify(predictor, [it["text"] for it in items])
    job, reviews, _ = _store(db, user, "batch", filename, items, preds, ms, errors, len(raw_rows))
    return {"job_id": job.id, "model_version": job.model_version, "total_rows": job.total_rows, "valid_rows": job.valid_rows,
            "invalid_rows": job.invalid_rows, "duration_ms": ms, "errors": errors,
            "results": [{"line": it["line"], "id": r.id, "external_id": it["external_id"], **{k: p[k] for k in ("label", "scores", "confidence", "low_confidence")}}
                        for it, r, p in zip(items, reviews, preds)]}


@router.get("/statistics", response_model=StatisticsOut, responses={k: ERRORS[k] for k in (400, 401, 422, 500)})
def statistics(date_from: date | None = None, date_to: date | None = None, source: str | None = Query(None, max_length=100),
               label: Label | None = None, model_version: str | None = Query(None, max_length=50),
               granularity: str = Query("day", pattern="^(day|week|month)$"),
               user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if date_from and date_to and date_from > date_to:
        raise ApiError(400, "date_from doit être <= date_to", "BAD_DATE_RANGE")
    return analytics.statistics(db, dict(date_from=date_from, date_to=date_to, source=source, label=label, model_version=model_version), granularity)
