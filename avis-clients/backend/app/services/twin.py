"""Digital Twin: observed state (snapshots + on-the-fly filtered state) and simulations.
Simulations only ever write twin_scenarios; observed tables are read-only here."""
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import LABELS
from app.errors import ApiError
from app.models import TwinScenario, TwinSnapshot, User
from app.services.analytics import UNKNOWN, aggregate, fetch_rows, group, shares_of


def build_state(rows) -> dict:
    return {**aggregate(rows),
            "by_source": group(rows, lambda r: r.source or UNKNOWN),
            "by_product": group(rows, lambda r: r.product or UNKNOWN),
            "by_period": [{"period": k, **v} for k, v in group(rows, lambda r: r.period_date.strftime("%Y-%m")).items()]}


def write_snapshot(db: Session, job_id: str | None) -> TwinSnapshot:
    snap = TwinSnapshot(job_id=job_id, state=build_state(fetch_rows(db)))
    db.add(snap)
    return snap


def observed_state(db: Session, date_from=None, date_to=None, source=None, product=None) -> dict:
    last = db.execute(select(TwinSnapshot).order_by(TwinSnapshot.id.desc()).limit(1)).scalar_one_or_none()
    rows = fetch_rows(db, date_from=date_from, date_to=date_to, source=source, product=product)
    return {"kind": "observed", "snapshot_id": last.id if last else None,
            "updated_at": last.created_at if last else None, **build_state(rows)}


def simulate_counts(obs: dict, p: dict) -> dict:
    total, counts = obs["total"], dict(obs["counts"])
    if p["type"] == "add_reviews":
        counts[p["label"]] += round(total * p["percent"] / 100)
        new_total = sum(counts.values())
        return {"total": new_total, "counts": counts, "shares": shares_of(counts, new_total)}
    # shift_share: move `points` pp of share, clipped to what from_label has
    shares = {k: 100 * counts[k] / total for k in LABELS}
    move = min(p["points"], shares[p["from_label"]])
    shares[p["from_label"]] -= move
    shares[p["to_label"]] += move
    sim_counts = {k: round(total * shares[k] / 100) for k in LABELS}
    return {"total": total, "counts": sim_counts, "shares": {k: round(v, 2) for k, v in shares.items()}}


def simulate(db: Session, user: User, params: dict) -> TwinScenario:
    obs = aggregate(fetch_rows(db, **{k: params.get(k) for k in ("date_from", "date_to", "source", "product")}))
    if obs["total"] == 0:
        raise ApiError(422, "Aucune donnée observée dans ce périmètre", "EMPTY_SCOPE")
    sim = simulate_counts(obs, params)
    delta = {k: round(sim["shares"][k] - obs["shares"][k], 2) for k in LABELS}
    stored = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in params.items() if v is not None}
    name = params.get("name") or (f"+{params['percent']:g} % {params['label']}" if params["type"] == "add_reviews"
                                  else f"{params['points']:g} pp {params['from_label']} -> {params['to_label']}")
    sc = TwinScenario(author_id=user.id, name=name, params=stored, observed=obs, simulated=sim, delta_pp=delta)
    db.add(sc)
    db.commit()
    return sc


def scenario_out(sc: TwinScenario, author: str) -> dict:
    return {"scenario_id": sc.id, "kind": "simulated", "name": sc.name, "params": sc.params, "author": author,
            "created_at": sc.created_at, "observed": sc.observed, "simulated": sc.simulated, "delta_pp": sc.delta_pp}


assert simulate_counts({"total": 100, "counts": {"positif": 50, "neutre": 20, "negatif": 30}},
                       {"type": "add_reviews", "label": "negatif", "percent": 10})["counts"]["negatif"] == 40
assert simulate_counts({"total": 100, "counts": {"positif": 3, "neutre": 67, "negatif": 30}},
                       {"type": "shift_share", "from_label": "positif", "to_label": "negatif", "points": 5})["shares"]["negatif"] == 33.0
