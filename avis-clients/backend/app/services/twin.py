"""Digital Twin: observed state (snapshots + on-the-fly filtered state), history, trend projection, alerts and simulations.

Rules from the spec: simulations only ever write twin_scenarios (observed tables are read-only here), simulated and
projected data are labelled as such, and every figure is computed from the stored predictions, never invented."""
import random
from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import LABELS
from app.errors import ApiError
from app.models import Prediction, Review, TwinScenario, TwinSnapshot, User
from app.services import twin_engine as engine
from app.services.analytics import (UNKNOWN, aggregate, auto_granularity, fetch_rows, group, period_key,
                                    period_offset, satisfaction_index, shares_of, shift_period)
from app.services.classifier import classify

MIN_VOLUME = 30          # below this a share is not a conclusion (spec 6.2: signal insufficient volume)
SCOPE_KEYS = ("date_from", "date_to", "source", "product")


# ------------------------------------------------------------------ observed state
def _quality(rows, total: int, periods: int) -> dict:
    warnings = []
    if total == 0:
        warnings.append("Aucune donnée observée dans ce périmètre.")
    elif total < MIN_VOLUME:
        warnings.append(f"Volume insuffisant ({total} avis, minimum {MIN_VOLUME}) : les parts ne permettent pas de conclure.")
    dates = [r.period_date for r in rows]
    return {"sufficient_volume": total >= MIN_VOLUME, "min_volume": MIN_VOLUME, "periods": periods,
            "earliest_review": min(dates).isoformat() if dates else None, "latest_review": max(dates).isoformat() if dates else None,
            "span_days": (max(dates) - min(dates)).days if dates else 0, "warnings": warnings}


def _kpis(rows, agg: dict) -> dict:
    total = agg["total"]
    low = sum(1 for r in rows if r.low_confidence)
    return {"index": agg["index"], "ci": engine.share_ci(agg["counts"], total),
            "avg_confidence": round(sum(r.confidence for r in rows) / total, 4) if total else 0.0,
            "low_confidence_count": low, "low_confidence_share": round(100 * low / total, 2) if total else 0.0,
            "models": dict(Counter(r.model_version for r in rows))}


def build_state(rows, granularity: str = "month") -> dict:
    gran = auto_granularity(rows) if granularity == "auto" else granularity
    agg = aggregate(rows)
    by_period = [{"period": k, **v} for k, v in group(rows, lambda r: period_key(r.period_date, gran)).items()]
    return {**agg, "granularity": gran, "kpis": _kpis(rows, agg),
            "data_quality": _quality(rows, agg["total"], len(by_period)),
            "by_source": group(rows, lambda r: r.source or UNKNOWN),
            "by_product": group(rows, lambda r: r.product or UNKNOWN),
            "by_period": by_period}


def write_snapshot(db: Session, job_id: str | None) -> TwinSnapshot:
    snap = TwinSnapshot(job_id=job_id, state=build_state(fetch_rows(db)))
    db.add(snap)
    return snap


def latest_snapshot(db: Session) -> TwinSnapshot | None:
    return db.execute(select(TwinSnapshot).order_by(TwinSnapshot.id.desc()).limit(1)).scalar_one_or_none()


def observed_state(db: Session, date_from=None, date_to=None, source=None, product=None, granularity: str = "month") -> dict:
    last = latest_snapshot(db)
    rows = fetch_rows(db, date_from=date_from, date_to=date_to, source=source, product=product)
    return {"kind": "observed", "snapshot_id": last.id if last else None,
            "updated_at": last.created_at if last else None, **build_state(rows, granularity)}


def refresh(db: Session) -> TwinSnapshot:
    """On-demand re-computation of the observed state from the stored predictions."""
    snap = write_snapshot(db, None)
    db.commit()
    return snap


# ------------------------------------------------------------------ history
def _snap_summary(snap: TwinSnapshot) -> dict:
    st = snap.state
    shares = st.get("shares") or {k: 0.0 for k in LABELS}
    return {"snapshot_id": snap.id, "created_at": snap.created_at, "job_id": snap.job_id, "total": st.get("total", 0),
            "counts": st.get("counts", {}), "shares": shares, "index": st.get("index", satisfaction_index(shares))}


def history(db: Session, limit: int = 100) -> list[dict]:
    """Snapshots, oldest first, so the chart reads left to right. The most recent `limit` are kept."""
    snaps = db.execute(select(TwinSnapshot).order_by(TwinSnapshot.id.desc()).limit(limit)).scalars().all()
    return [_snap_summary(s) for s in reversed(snaps)]


def snapshot_diff(db: Session, base_id: int, target_id: int | None) -> dict:
    base = db.get(TwinSnapshot, base_id)
    if base is None:
        raise ApiError(404, "Instantané introuvable", "NOT_FOUND")
    if target_id is None:
        agg = aggregate(fetch_rows(db))
        target = {"snapshot_id": None, "created_at": None, "job_id": None, **agg}
    else:
        snap = db.get(TwinSnapshot, target_id)
        if snap is None:
            raise ApiError(404, "Instantané introuvable", "NOT_FOUND")
        target = _snap_summary(snap)
    b = _snap_summary(base)
    return {"base": b, "target": target, "delta_pp": {k: round(target["shares"][k] - b["shares"][k], 2) for k in LABELS},
            "index_delta": round(target["index"] - b["index"], 2), "added_reviews": target["total"] - b["total"]}


# ------------------------------------------------------------------ trend projection
def _series(rows, gran: str) -> list[dict]:
    grouped = group(rows, lambda r: period_key(r.period_date, gran))
    keys = list(grouped)
    return [{"period": k, "offset": period_offset(k, keys[0], gran), "total": v["total"], "shares": v["shares"], "index": v["index"]}
            for k, v in grouped.items()]


def forecast(db: Session, scope: dict, granularity: str, horizon: int) -> dict:
    rows = fetch_rows(db, **{k: scope.get(k) for k in SCOPE_KEYS})
    gran = auto_granularity(rows) if granularity == "auto" else granularity
    points = _series(rows, gran)
    if len(points) < engine.MIN_FORECAST_PERIODS:
        raise ApiError(422, f"Historique insuffisant : {len(points)} période(s) en granularité « {gran} », "
                            f"{engine.MIN_FORECAST_PERIODS} minimum requises pour projeter une tendance.", "INSUFFICIENT_HISTORY")
    gap = engine.typical_gap(points)
    keys = [shift_period(points[-1]["period"], gran, i * gap) for i in range(1, horizon + 1)]
    out = engine.forecast(points, horizon, keys)
    bt = out["backtest"]
    warnings = []
    if not bt["beats_naive"]:
        warnings.append("Lors du test sur les dernières périodes, cette projection n'a pas fait mieux qu'une simple reconduction "
                        "de la dernière valeur : à interpréter avec une grande prudence.")
    if not any(t["significant"] for t in out["trend"].values()):
        warnings.append("Aucune tendance statistiquement significative (seuil 5 %) : la projection prolonge surtout le niveau actuel.")
    largest_gap = engine.max_gap(points)
    if largest_gap >= 10 and largest_gap >= 10 * gap:
        warnings.append(f"Écart temporel important détecté ({largest_gap} périodes contre un pas médian de {gap}) : "
                        "la tendance linéaire peut être fortement faussée. Filtrez la plage « Du / Au » pour une projection cohérente.")
    if any(f["volume"] <= 0.0 for f in out["forecast"]) or any(
        f["shares"][k] <= 0.0 or f["shares"][k] >= 100.0 for f in out["forecast"] for k in LABELS
    ):
        warnings.append("Certaines valeurs projetées atteignent une borne (0 % / 100 % ou volume nul) : "
                        "la tendance linéaire sature sur cet horizon.")
    return {"kind": "projected", "granularity": gran, "horizon": horizon, "periods_used": len(points),
            "scope": {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in scope.items() if v}, **out,
            "reliable": bool(bt["beats_naive"]), "warnings": warnings,
            "disclaimer": "Projection statistique d'une tendance passée, pas une prévision certaine."}


# ------------------------------------------------------------------ alerts
PLURAL = {"positif": "positifs", "neutre": "neutres", "negatif": "négatifs"}


def _anomaly_severity(z: float, label: str, z_threshold: float) -> tuple[str, bool]:
    """A shift towards more negative (or fewer positive) reviews is bad news; the opposite is reported as information only."""
    bad = (z > 0) == (label == "negatif") if label != "neutre" else False
    if not bad:
        return "info", False
    return ("critical" if abs(z) >= 1.5 * z_threshold else "warning"), True


def _alert(kind: str, severity: str, scope: str, message: str, **metrics) -> dict:
    return {"type": kind, "severity": severity, "scope": scope, "message": message, "metrics": metrics}


def alerts(db: Session, scope: dict, granularity: str, negative_threshold: float, z_threshold: float, min_volume: int) -> dict:
    rows = fetch_rows(db, **{k: scope.get(k) for k in SCOPE_KEYS})
    gran = auto_granularity(rows) if granularity == "auto" else granularity
    agg = aggregate(rows)
    found: list[dict] = []
    if agg["total"] < min_volume:
        found.append(_alert("insufficient_volume", "info", "global",
                            f"Volume insuffisant ({agg['total']} avis, minimum {min_volume}) : aucune alerte statistique n'est émise."))
        return _alerts_out(found, agg, gran, negative_threshold, z_threshold, min_volume)

    def threshold(label: str, a: dict):
        lo, hi = engine.wilson(a["counts"]["negatif"], a["total"])
        share = a["shares"]["negatif"]
        if share <= negative_threshold:
            return
        sev = "critical" if lo > negative_threshold else "warning"
        tail = ("même la borne basse de l'intervalle à 95 % dépasse le seuil" if sev == "critical"
                else "l'intervalle à 95 % inclut encore le seuil")
        found.append(_alert("threshold", sev, label, f"{label} : {share:g} % d'avis négatifs (seuil {negative_threshold:g} %) ; {tail} [{lo:g} ; {hi:g}].",
                            share=share, ci=[lo, hi], threshold=negative_threshold, n=a["total"]))

    threshold("global", agg)
    segments = {"source": group(rows, lambda r: r.source or UNKNOWN), "produit": group(rows, lambda r: r.product or UNKNOWN)}
    for dim, groups in segments.items():
        for name, a in groups.items():
            if a["total"] >= min_volume:
                threshold(f"{dim} « {name} »", a)
        if len(groups) > 1:
            for hit in engine.compare_to_rest(groups, "negatif", min_volume, z_threshold):
                sev, bad = _anomaly_severity(hit["z"], "negatif", z_threshold)
                found.append(_alert("segment_anomaly", sev, f"{dim} « {hit['group']} »",
                                    f"{dim} « {hit['group']} » : {hit['share']:g} % d'avis négatifs contre {hit['rest_share']:g} % pour les autres, "
                                    f"écart {'défavorable' if bad else 'favorable'} significatif (z = {hit['z']:g}).", bad=bad, **hit))
    periods = group(rows, lambda r: period_key(r.period_date, gran))
    if len(periods) > 2:
        for lab in ("negatif", "positif"):
            for hit in engine.compare_to_rest(periods, lab, min_volume, z_threshold):
                sev, bad = _anomaly_severity(hit["z"], lab, z_threshold)
                found.append(_alert("period_anomaly", sev, f"période {hit['group']}",
                                    f"Période {hit['group']} : {hit['share']:g} % d'avis {PLURAL[lab]} contre {hit['rest_share']:g} % sur les autres périodes "
                                    f"({'hausse' if hit['z'] > 0 else 'baisse'} atypique, z = {hit['z']:g}).", bad=bad, **hit))
    return _alerts_out(found, agg, gran, negative_threshold, z_threshold, min_volume)


def _alerts_out(found: list[dict], agg: dict, gran: str, thr: float, z: float, mv: int) -> dict:
    order = {"critical": 0, "warning": 1, "info": 2}
    found.sort(key=lambda a: (order[a["severity"]], -abs(a["metrics"].get("z", 0))))
    for i, a in enumerate(found, 1):
        a["id"] = i
    return {"total_reviews": agg["total"], "granularity": gran, "negative_threshold": thr, "z_threshold": z, "min_volume": mv,
            "summary": {s: sum(1 for a in found if a["severity"] == s) for s in order}, "alerts": found}


# ------------------------------------------------------------------ simulations
def _agg(counts: dict[str, int]) -> dict:
    total = sum(counts.values())
    shares = shares_of(counts, total)
    return {"total": total, "counts": counts, "shares": shares, "index": satisfaction_index(shares)}


def simulate_counts(obs: dict, p: dict) -> dict:
    total, counts = obs["total"], dict(obs["counts"])
    if p["type"] == "add_reviews":
        counts[p["label"]] += round(total * p["percent"] / 100)
        return _agg(counts)
    # shift_share: move `points` pp of share, clipped to what from_label has
    shares = {k: 100 * counts[k] / total for k in LABELS}
    move = min(p["points"], shares[p["from_label"]])
    shares[p["from_label"]] -= move
    shares[p["to_label"]] += move
    sim_counts = {k: round(total * shares[k] / 100) for k in LABELS}
    return {"total": total, "counts": sim_counts, "shares": {k: round(v, 2) for k, v in shares.items()},
            "index": round(shares["positif"] - shares["negatif"], 2)}


def _reach(obs: dict, p: dict) -> tuple[dict, dict]:
    try:
        r = engine.reach_target(obs["counts"], p["label"], p["target_pct"])
    except ValueError as e:
        raise ApiError(422, f"Cible inatteignable : {e}", "UNREACHABLE_TARGET")
    counts = {k: obs["counts"][k] + r["added"][k] for k in LABELS}
    return _agg(counts), {"direction": r["direction"], "required_reviews": r["required"], "added": r["added"],
                          "required_pct_of_volume": round(100 * r["required"] / obs["total"], 2), "target_pct": p["target_pct"],
                          "label": p["label"], "current_pct": obs["shares"][p["label"]]}


def _counterfactual(db: Session, rows, p: dict, loader) -> tuple[dict, dict, dict]:
    """Re-classify a deterministic sample of the stored reviews with another registered model: what the observed
    distribution would have been had that model been used. Observed is measured on the same sample."""
    ids = sorted(r.review_id for r in rows)
    sample = sorted(random.Random(42).sample(ids, min(p["sample_size"], len(ids))))
    stored = {r.review_id: (r.label, r.model_version) for r in rows}
    texts: dict[int, str] = {}
    for i in range(0, len(sample), 500):
        texts.update(db.execute(select(Review.id, Review.text).where(Review.id.in_(sample[i:i + 500]))).all())
    preds, ms = classify(loader(p["model_version"]), [texts[i] for i in sample])
    obs_counts, new_counts = Counter({k: 0 for k in LABELS}), Counter({k: 0 for k in LABELS})
    moves = {a: {b: 0 for b in LABELS} for a in LABELS}
    for rid, pr in zip(sample, preds):
        old = stored[rid][0]
        obs_counts[old] += 1
        new_counts[pr["label"]] += 1
        moves[old][pr["label"]] += 1
    agree = sum(moves[k][k] for k in LABELS)
    details = {"model_version": p["model_version"], "sample_size": len(sample), "population": len(ids),
               "stored_models": dict(Counter(stored[i][1] for i in sample)),
               "agreement_pct": round(100 * agree / len(sample), 2), "transitions": moves,
               "avg_confidence": round(sum(x["confidence"] for x in preds) / len(preds), 4), "inference_ms": ms,
               "note": "Distribution recalculée en reclassant un échantillon réel avec l'autre modèle ; ce n'est pas une mesure de justesse."}
    return _agg(dict(obs_counts)), _agg(dict(new_counts)), details


def _inject(db: Session, obs: dict, p: dict, loader) -> tuple[dict, dict]:
    """The user's hypothetical reviews are classified FOR REAL by the chosen model, then added to the observed counts."""
    preds, ms = classify(loader(p.get("model_version")), p["texts"])
    added = Counter({k: 0 for k in LABELS})
    for r in preds:
        added[r["label"]] += 1
    counts = {k: obs["counts"][k] + added[k] for k in LABELS}
    items = [{"text": t if len(t) <= 160 else t[:157] + "...", "label": r["label"], "confidence": r["confidence"],
              "low_confidence": r["low_confidence"], "scores": r["scores"]} for t, r in zip(p["texts"], preds)]
    return _agg(counts), {"model_version": preds[0]["model_version"], "injected": len(preds), "added": dict(added), "items": items,
                          "low_confidence_count": sum(r["low_confidence"] for r in preds), "inference_ms": ms,
                          "note": "Avis hypothétiques classés par le vrai modèle ; ils ne sont pas enregistrés dans les données observées."}


def _monte_carlo(obs: dict, p: dict) -> tuple[dict, dict]:
    mc = engine.monte_carlo(obs["counts"], p["batch_size"], p["draws"], p["negative_boost"], p["threshold_pct"])
    counts = {k: obs["counts"][k] + mc["expected_batch_counts"][k] for k in LABELS}
    return _agg(counts), {**mc, "draws": p["draws"], "batch_size": p["batch_size"], "negative_boost": p["negative_boost"],
                          "threshold_pct": p["threshold_pct"], "seed": 42,
                          "note": "Tirages réels (Dirichlet + multinomiale) à partir de la répartition observée ; ce n'est pas une prévision."}


def _default_name(p: dict) -> str:
    t = p["type"]
    if t == "add_reviews":
        return f"+{p['percent']:g} % {p['label']}"
    if t == "shift_share":
        return f"{p['points']:g} pp {p['from_label']} -> {p['to_label']}"
    if t == "reach_target":
        return f"Atteindre {p['target_pct']:g} % {p['label']}"
    if t == "inject_reviews":
        return f"{len(p['texts'])} avis injecté(s)"
    if t == "monte_carlo":
        return f"Monte-Carlo +{p['batch_size']} avis" + (f" (négatifs x{p['negative_boost']:g})" if p["negative_boost"] != 1 else "")
    return f"Modèle {p['model_version']}"


def simulate(db: Session, user: User, params: dict, loader=None, extra_details: dict | None = None) -> TwinScenario:
    rows = fetch_rows(db, **{k: params.get(k) for k in SCOPE_KEYS})
    obs = aggregate(rows)
    if obs["total"] == 0:
        raise ApiError(422, "Aucune donnée observée dans ce périmètre", "EMPTY_SCOPE")
    details: dict = {}
    t = params["type"]
    if t in ("add_reviews", "shift_share"):
        sim = simulate_counts(obs, params)
    elif t == "reach_target":
        sim, details = _reach(obs, params)
    elif t == "inject_reviews":
        sim, details = _inject(db, obs, params, loader)
    elif t == "monte_carlo":
        sim, details = _monte_carlo(obs, params)
    else:
        obs, sim, details = _counterfactual(db, rows, params, loader)
    delta = {k: round(sim["shares"][k] - obs["shares"][k], 2) for k in LABELS}
    delta_index = round(sim["index"] - obs["index"], 2)
    stored = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in params.items() if v is not None}
    sc = TwinScenario(author_id=user.id, name=params.get("name") or _default_name(params), params=stored, observed=obs,
                      simulated=sim, delta_pp=delta, details={**details, "index_delta": delta_index, **(extra_details or {})})
    db.add(sc)
    db.commit()
    return sc


def rerun(db: Session, user: User, sc: TwinScenario, loader=None) -> TwinScenario:
    """Same hypothesis, applied to today's observed data (the original scenario is left untouched)."""
    from pydantic import TypeAdapter, ValidationError

    from app.schemas import SimulateIn

    try:
        params = TypeAdapter(SimulateIn).validate_python(sc.params).model_dump()
    except ValidationError:
        raise ApiError(422, "Les paramètres de ce scénario ne sont plus valides", "VALIDATION_ERROR")
    params["name"] = f"{sc.name} (rejoué)"[:200]
    return simulate(db, user, params, loader, extra_details={"rerun_of": sc.id})


def scenario_out(sc: TwinScenario, author: str) -> dict:
    sim, obs = sc.simulated, sc.observed
    return {"scenario_id": sc.id, "kind": "simulated", "name": sc.name, "params": sc.params, "author": author,
            "created_at": sc.created_at, "observed": obs, "simulated": sim, "delta_pp": sc.delta_pp, "details": sc.details or {}}


assert simulate_counts({"total": 100, "counts": {"positif": 50, "neutre": 20, "negatif": 30}},
                       {"type": "add_reviews", "label": "negatif", "percent": 10})["counts"]["negatif"] == 40
assert simulate_counts({"total": 100, "counts": {"positif": 3, "neutre": 67, "negatif": 30}},
                       {"type": "shift_share", "from_label": "positif", "to_label": "negatif", "points": 5})["shares"]["negatif"] == 33.0
