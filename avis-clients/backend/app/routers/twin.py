from datetime import date

from fastapi import APIRouter, Body, Depends, Query, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user, get_predictor_loader
from app.errors import ApiError
from app.models import TwinScenario, User
from app.schemas import (ERRORS, AlertsOut, ForecastOut, ScenarioCompareOut, ScenarioOut, ScenarioPage, SimulateIn,
                         TwinDiffOut, TwinHistoryOut, TwinStateOut, CityStatsOut)
from app.services import geo, twin

router = APIRouter(prefix="/digital-twin", tags=["digital-twin"], responses={k: ERRORS[k] for k in (401, 422, 500)})

GRANULARITY = "^(auto|day|week|month)$"


def _scope(date_from: date | None, date_to: date | None, source: str | None, product: str | None) -> dict:
    if date_from and date_to and date_from > date_to:
        raise ApiError(400, "date_from doit être <= date_to", "BAD_DATE_RANGE")
    return {"date_from": date_from, "date_to": date_to, "source": source, "product": product}


@router.get("/state", response_model=TwinStateOut, responses={400: ERRORS[400]})
def state(date_from: date | None = None, date_to: date | None = None, source: str | None = Query(None, max_length=100),
          product: str | None = Query(None, max_length=100), granularity: str = Query("month", pattern=GRANULARITY),
          user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Observed state: counts, shares with 95 % intervals, satisfaction index, breakdowns, data-quality warnings."""
    s = _scope(date_from, date_to, source, product)
    return twin.observed_state(db, s["date_from"], s["date_to"], s["source"], s["product"], granularity)


@router.post("/refresh", status_code=201, response_model=TwinStateOut)
def refresh(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Recompute the observed twin from the stored predictions and store a new timestamped snapshot."""
    twin.refresh(db)
    return twin.observed_state(db)


@router.get("/history", response_model=TwinHistoryOut)
def history(limit: int = Query(100, ge=1, le=500), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Timestamped snapshots of the twin (one per validated import), oldest first."""
    return {"items": twin.history(db, limit)}


@router.get("/diff", response_model=TwinDiffOut, responses={404: ERRORS[404]})
def diff(base_snapshot_id: int, target_snapshot_id: int | None = Query(None, description="omis = état observé actuel"),
         user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Change in shares and satisfaction index between a snapshot and another one (or the current state)."""
    return twin.snapshot_diff(db, base_snapshot_id, target_snapshot_id)


@router.get("/cities", response_model=CityStatsOut, responses={400: ERRORS[400]})
def cities(date_from: date | None = None, date_to: date | None = None, source: str | None = Query(None, max_length=100),
           product: str | None = Query(None, max_length=100), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Observed sentiment per city, for the world heatmap. Read-only; coordinates come from an offline gazetteer."""
    if date_from and date_to and date_from > date_to:
        raise ApiError(400, "date_from doit être <= date_to", "BAD_DATE_RANGE")
    return geo.city_stats(db, date_from, date_to, source, product)


@router.get("/forecast", response_model=ForecastOut, responses={400: ERRORS[400]})
def forecast(date_from: date | None = None, date_to: date | None = None, source: str | None = Query(None, max_length=100),
             product: str | None = Query(None, max_length=100), granularity: str = Query("auto", pattern=GRANULARITY),
             horizon: int = Query(7, ge=1, le=30), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Trend projection (weighted linear trend, 95 % prediction intervals, back-tested against a naive baseline). Labelled projected."""
    return twin.forecast(db, _scope(date_from, date_to, source, product), granularity, horizon)


@router.get("/alerts", response_model=AlertsOut, responses={400: ERRORS[400]})
def alerts(date_from: date | None = None, date_to: date | None = None, source: str | None = Query(None, max_length=100),
           product: str | None = Query(None, max_length=100), granularity: str = Query("auto", pattern=GRANULARITY),
           negative_threshold: float = Query(50.0, ge=0, le=100, description="part de négatifs (%) au-delà de laquelle alerter"),
           z_threshold: float = Query(3.0, ge=1, le=10, description="seuil |z| des tests de proportions"),
           min_volume: int = Query(30, ge=5, le=100000, description="volume minimal pour tester un groupe"),
           user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Threshold and statistical-anomaly alerts computed from the observed predictions."""
    return twin.alerts(db, _scope(date_from, date_to, source, product), granularity, negative_threshold, z_threshold, min_volume)


@router.post("/simulate", status_code=201, response_model=ScenarioOut, responses={404: ERRORS[404], 503: ERRORS[503]})
def simulate(params: SimulateIn = Body(openapi_examples={
        "add": {"summary": "+10 % d'avis négatifs", "value": {"type": "add_reviews", "label": "negatif", "percent": 10}},
        "shift": {"summary": "5 pp positif -> négatif", "value": {"type": "shift_share", "from_label": "positif", "to_label": "negatif", "points": 5}},
        "target": {"summary": "Combien d'avis pour atteindre 70 % de négatifs", "value": {"type": "reach_target", "label": "negatif", "target_pct": 70}},
        "model": {"summary": "Et si un autre modèle avait classé ?", "value": {"type": "model_counterfactual", "model_version": "sentiment-logreg-v1", "sample_size": 500}}}),
        user: User = Depends(get_current_user), db: Session = Depends(get_db), loader=Depends(get_predictor_loader)):
    sc = twin.simulate(db, user, params.model_dump(), loader)
    return twin.scenario_out(sc, user.username)


@router.get("/scenarios", response_model=ScenarioPage)
def scenarios(page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100),
              user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    total = db.scalar(select(func.count(TwinScenario.id)))
    rows = db.execute(select(TwinScenario, User.username).join(User, User.id == TwinScenario.author_id)
                      .order_by(TwinScenario.id.desc()).offset((page - 1) * page_size).limit(page_size)).all()
    return {"items": [twin.scenario_out(s, u) for s, u in rows], "page": page, "page_size": page_size, "total": total}


@router.get("/scenarios/compare", response_model=ScenarioCompareOut, responses={400: ERRORS[400], 404: ERRORS[404]})
def compare(ids: str = Query(..., description="identifiants séparés par des virgules (2 à 6)"),
            user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    try:
        wanted = list(dict.fromkeys(int(x) for x in ids.split(",") if x.strip()))
    except ValueError:
        raise ApiError(400, "ids doit être une liste d'entiers", "BAD_REQUEST")
    if not 2 <= len(wanted) <= 6:
        raise ApiError(400, "Comparer entre 2 et 6 scénarios", "BAD_REQUEST")
    found = {s.id: (s, u) for s, u in db.execute(select(TwinScenario, User.username).join(User, User.id == TwinScenario.author_id)
                                                 .where(TwinScenario.id.in_(wanted))).all()}
    if missing := [i for i in wanted if i not in found]:
        raise ApiError(404, f"Scénario(s) introuvable(s) : {missing}", "NOT_FOUND")
    return {"scenarios": [twin.scenario_out(*found[i]) for i in wanted]}


def _get(db: Session, scenario_id: int) -> TwinScenario:
    sc = db.get(TwinScenario, scenario_id)
    if not sc:
        raise ApiError(404, "Scénario introuvable", "NOT_FOUND")
    return sc


@router.get("/scenarios/{scenario_id}", response_model=ScenarioOut, responses={404: ERRORS[404]})
def scenario(scenario_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sc = _get(db, scenario_id)
    return twin.scenario_out(sc, db.get(User, sc.author_id).username)


@router.post("/scenarios/{scenario_id}/rerun", status_code=201, response_model=ScenarioOut, responses={404: ERRORS[404], 503: ERRORS[503]})
def rerun(scenario_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db), loader=Depends(get_predictor_loader)):
    """Apply the same hypothesis to today's observed data; stored as a new scenario."""
    return twin.scenario_out(twin.rerun(db, user, _get(db, scenario_id), loader), user.username)


@router.delete("/scenarios/{scenario_id}", status_code=204, responses={403: ERRORS[403], 404: ERRORS[404]})
def delete_scenario(scenario_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Only the author or an administrator can delete a scenario. Observed data is never touched."""
    sc = _get(db, scenario_id)
    if sc.author_id != user.id and user.role != "admin":
        raise ApiError(403, "Seul l'auteur ou un administrateur peut supprimer ce scénario", "FORBIDDEN")
    db.delete(sc)
    db.commit()
    return Response(status_code=204)
