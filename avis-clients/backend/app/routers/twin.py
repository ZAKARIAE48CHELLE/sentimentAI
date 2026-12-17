from datetime import date

from fastapi import APIRouter, Body, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user
from app.errors import ApiError
from app.models import TwinScenario, User
from app.schemas import ERRORS, ScenarioOut, ScenarioPage, SimulateIn, TwinStateOut
from app.services import twin

router = APIRouter(prefix="/digital-twin", tags=["digital-twin"], responses={k: ERRORS[k] for k in (401, 422, 500)})


@router.get("/state", response_model=TwinStateOut, responses={400: ERRORS[400]})
def state(date_from: date | None = None, date_to: date | None = None, source: str | None = Query(None, max_length=100),
          product: str | None = Query(None, max_length=100), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if date_from and date_to and date_from > date_to:
        raise ApiError(400, "date_from doit être <= date_to", "BAD_DATE_RANGE")
    return twin.observed_state(db, date_from, date_to, source, product)


@router.post("/simulate", status_code=201, response_model=ScenarioOut)
def simulate(params: SimulateIn = Body(openapi_examples={
        "add": {"summary": "+10 % d'avis négatifs", "value": {"type": "add_reviews", "label": "negatif", "percent": 10}},
        "shift": {"summary": "5 pp positif -> négatif", "value": {"type": "shift_share", "from_label": "positif", "to_label": "negatif", "points": 5}}}),
        user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sc = twin.simulate(db, user, params.model_dump())
    return twin.scenario_out(sc, user.username)


@router.get("/scenarios", response_model=ScenarioPage)
def scenarios(page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100),
              user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    total = db.scalar(select(func.count(TwinScenario.id)))
    rows = db.execute(select(TwinScenario, User.username).join(User, User.id == TwinScenario.author_id)
                      .order_by(TwinScenario.id.desc()).offset((page - 1) * page_size).limit(page_size)).all()
    return {"items": [twin.scenario_out(s, u) for s, u in rows], "page": page, "page_size": page_size, "total": total}


@router.get("/scenarios/{scenario_id}", response_model=ScenarioOut, responses={404: ERRORS[404]})
def scenario(scenario_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sc = db.get(TwinScenario, scenario_id)
    if not sc:
        raise ApiError(404, "Scénario introuvable", "NOT_FOUND")
    return twin.scenario_out(sc, db.get(User, sc.author_id).username)
