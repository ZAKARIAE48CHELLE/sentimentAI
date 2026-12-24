"""Observed-data aggregation shared by /sentiment/statistics and the Digital Twin.

shortcut: rows are filtered in SQL then aggregated in Python (portable SQLite/PG, day/week/month without
dialect-specific date functions); fine up to a few 100k predictions, move to SQL GROUP BY beyond that.
"""
from collections import defaultdict
from datetime import date

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import LABELS
from app.models import Prediction, Review

UNKNOWN = "inconnue"


def fetch_rows(db: Session, date_from: date | None = None, date_to: date | None = None, source: str | None = None,
               product: str | None = None, label: str | None = None, model_version: str | None = None) -> list:
    q = select(Prediction.label, Review.source, Review.product, Review.period_date, Prediction.model_version,
               Prediction.low_confidence, Prediction.confidence, Review.id.label("review_id")).join(Review, Review.id == Prediction.review_id)
    if date_from:
        q = q.where(Review.period_date >= date_from)
    if date_to:
        q = q.where(Review.period_date <= date_to)
    if source:
        q = q.where(or_(Review.source.is_(None), Review.source == UNKNOWN) if source == UNKNOWN else Review.source == source)
    if product:
        q = q.where(or_(Review.product.is_(None), Review.product == UNKNOWN) if product == UNKNOWN else Review.product == product)
    if label:
        q = q.where(Prediction.label == label)
    if model_version:
        q = q.where(Prediction.model_version == model_version)
    return db.execute(q).all()


def shares_of(counts: dict[str, int], total: int) -> dict[str, float]:
    return {k: round(100 * counts[k] / total, 2) if total else 0.0 for k in LABELS}


def satisfaction_index(shares: dict[str, float]) -> float:
    """Net satisfaction in points, -100..+100: share of positive minus share of negative reviews."""
    return round(shares["positif"] - shares["negatif"], 2)


def aggregate(rows) -> dict:
    counts = {k: 0 for k in LABELS}
    for r in rows:
        counts[r.label] += 1
    total = len(rows)
    shares = shares_of(counts, total)
    return {"total": total, "counts": counts, "shares": shares, "index": satisfaction_index(shares)}


def group(rows, key) -> dict[str, dict]:
    buckets: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = defaultdict(int)
    for r in rows:
        k = key(r)
        counts = buckets.get(k)
        if counts is None:
            counts = {lab: 0 for lab in LABELS}
            buckets[k] = counts
        counts[r.label] += 1
        totals[k] += 1
    out = {}
    for k in sorted(buckets):
        counts = buckets[k]
        shares = shares_of(counts, totals[k])
        out[k] = {"total": totals[k], "counts": counts, "shares": shares, "index": satisfaction_index(shares)}
    return out


def period_key(d: date, granularity: str) -> str:
    if granularity == "month":
        return d.strftime("%Y-%m")
    if granularity == "week":
        y, w, _ = d.isocalendar()
        return f"{y}-W{w:02d}"
    return d.isoformat()


def statistics(db: Session, filters: dict, granularity: str) -> dict:
    rows = fetch_rows(db, **filters)
    agg = aggregate(rows)
    by_source = group(rows, lambda r: r.source or UNKNOWN)
    by_model = group(rows, lambda r: r.model_version)
    series = group(rows, lambda r: period_key(r.period_date, granularity))
    all_sources = db.execute(select(Review.source).distinct()).scalars().all()
    all_versions = db.execute(select(Prediction.model_version).distinct()).scalars().all()
    return {
        "filters": {**{k: (v.isoformat() if isinstance(v, date) else v) for k, v in filters.items()}, "granularity": granularity},
        **agg,
        "low_confidence_count": sum(1 for r in rows if r.low_confidence),
        "by_source": [{"source": k, "total": v["total"], "counts": v["counts"]} for k, v in by_source.items()],
        "by_model": [{"model_version": k, "total": v["total"]} for k, v in by_model.items()],
        "timeseries": [{"period": k, **v["counts"], "total": v["total"]} for k, v in series.items()],
        "sources": sorted({s or UNKNOWN for s in all_sources}),
        "model_versions": sorted(all_versions),
    }


def period_start(key: str, granularity: str) -> date:
    """First day of a period key produced by period_key()."""
    if granularity == "month":
        y, m = key.split("-")
        return date(int(y), int(m), 1)
    if granularity == "week":
        y, w = key.split("-W")
        return date.fromisocalendar(int(y), int(w), 1)
    return date.fromisoformat(key)


def period_offset(key: str, first_key: str, granularity: str) -> int:
    """Whole periods between two keys (gaps count, so a missing day stays a missing day)."""
    a, b = period_start(key, granularity), period_start(first_key, granularity)
    if granularity == "month":
        return (a.year - b.year) * 12 + a.month - b.month
    return (a - b).days // (7 if granularity == "week" else 1)


def shift_period(key: str, granularity: str, n: int) -> str:
    """Key of the period n steps after `key`."""
    d = period_start(key, granularity)
    if granularity == "month":
        months = d.year * 12 + d.month - 1 + n
        d = date(months // 12, months % 12 + 1, 1)
    else:
        d = date.fromordinal(d.toordinal() + n * (7 if granularity == "week" else 1))
    return period_key(d, granularity)


def auto_granularity(rows) -> str:
    """day up to ~2 months of data, week up to ~2 years, month beyond.
    Uses the 5th-95th percentile span when there are >= 20 rows so a few outlier dates do not collapse the view."""
    if not rows:
        return "month"
    dates = sorted(r.period_date for r in rows)
    if len(dates) >= 20:
        lo = int(len(dates) * 0.05)
        hi = min(len(dates) - 1, int(len(dates) * 0.95))
        span = (dates[hi] - dates[lo]).days
    else:
        span = (dates[-1] - dates[0]).days
    return "day" if span <= 62 else "week" if span <= 730 else "month"
