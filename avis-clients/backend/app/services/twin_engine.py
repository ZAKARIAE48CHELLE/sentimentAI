"""Pure statistics for the Digital Twin (no database, no HTTP): confidence intervals, significance tests,
trend projection with a back-test, and the inverse "how many reviews to reach X %" solver.

Everything here is computed from the counts it is given; nothing is invented. Functions return plain dicts/floats."""
import math

import numpy as np
from scipy import stats

from app.config import LABELS

MIN_FORECAST_PERIODS = 5


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion k/n, in percent. Stays inside [0, 100] even for tiny n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(100 * max(0.0, centre - half), 2), round(100 * min(1.0, centre + half), 2)


def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """z statistic and two-sided p-value for H0: p1 == p2 (pooled). (0, 1) when it cannot be computed."""
    if n1 <= 0 or n2 <= 0:
        return 0.0, 1.0
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (k1 / n1 - k2 / n2) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def share_ci(counts: dict[str, int], total: int) -> dict[str, list[float]]:
    return {k: list(wilson(counts[k], total)) for k in LABELS}


# ---------------------------------------------------------------- trend projection
def _wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    X = np.column_stack([np.ones_like(x), x])
    XtW = X.T * w
    xtwx_inv = np.linalg.pinv(XtW @ X)
    beta = xtwx_inv @ (XtW @ y)
    resid = y - X @ beta
    df = max(len(x) - 2, 1)
    s2 = float(np.sum(w * resid ** 2) / df)
    se_slope = math.sqrt(max(s2 * xtwx_inv[1, 1], 0.0))
    return {"beta": beta, "s2": s2, "df": df, "xtwx_inv": xtwx_inv, "se_slope": se_slope}


def _predict(fit: dict, x_new: float, w_new: float, level: float = 0.95) -> tuple[float, float, float]:
    x0 = np.array([1.0, x_new])
    mean = float(x0 @ fit["beta"])
    var = fit["s2"] * (1 / max(w_new, 1e-9) + float(x0 @ fit["xtwx_inv"] @ x0))
    half = float(stats.t.ppf(0.5 + level / 2, fit["df"])) * math.sqrt(max(var, 0.0))
    return mean, mean - half, mean + half


def _normalise(values: dict[str, float]) -> dict[str, float]:
    clipped = {k: min(max(v, 0.0), 100.0) for k, v in values.items()}
    s = sum(clipped.values())
    return {k: (100 * v / s if s else 100 / len(clipped)) for k, v in clipped.items()}


def _fit_all(points: list[dict]) -> dict:
    x = np.array([p["offset"] for p in points], dtype=float)
    w = np.array([max(p["total"], 1) for p in points], dtype=float)
    out = {k: _wls(x, np.array([p["shares"][k] for p in points], dtype=float), w) for k in LABELS}
    out["volume"] = _wls(x, np.array([p["total"] for p in points], dtype=float), np.ones_like(x))
    out["_mean_w"] = float(w.mean())
    return out


def _project(fits: dict, offset: float) -> dict[str, float]:
    return _normalise({k: _predict(fits[k], offset, fits["_mean_w"])[0] for k in LABELS})


def typical_gap(points: list[dict]) -> int:
    """Typical spacing between consecutive periods using the median gap, so one huge hole does not skew future dates."""
    if len(points) < 2:
        return 1
    diffs = [points[i]["offset"] - points[i - 1]["offset"] for i in range(1, len(points))]
    positive = [d for d in diffs if d > 0]
    if not positive:
        return 1
    return max(1, round(float(np.median(positive))))


def max_gap(points: list[dict]) -> int:
    """Largest spacing between consecutive periods."""
    if len(points) < 2:
        return 0
    return max(points[i]["offset"] - points[i - 1]["offset"] for i in range(1, len(points)))


def forecast(points: list[dict], horizon: int, step_keys: list[str]) -> dict:
    """Weighted linear trend of each class share (weights = review volume) with 95 % prediction intervals,
    a significance test on every slope, and a back-test against "carry the last value forward".

    points: [{"period", "offset", "total", "shares": {label: pct}}] sorted by offset, with real gaps preserved.
    step_keys: period keys of the `horizon` future periods. Raises ValueError when there is too little history."""
    n = len(points)
    if n < MIN_FORECAST_PERIODS:
        raise ValueError(f"{MIN_FORECAST_PERIODS} périodes d'historique minimum requises, {n} disponible(s)")
    fits = _fit_all(points)
    last = points[-1]["offset"]
    gap = typical_gap(points)  # typical spacing when there are holes
    trend = {}
    for k in LABELS:
        slope = float(fits[k]["beta"][1])
        if fits[k]["se_slope"] > 1e-12:
            p = float(2 * stats.t.sf(abs(slope / fits[k]["se_slope"]), fits[k]["df"]))
        else:  # zero residual: a perfectly straight series is significant unless it is flat
            p = 0.0 if abs(slope) > 1e-9 else 1.0
        trend[k] = {"slope_pp_per_period": round(slope, 4), "p_value": round(p, 6), "significant": bool(p < 0.05)}

    proj = []
    for i, key in enumerate(step_keys[:horizon], start=1):
        off = last + i * gap
        vol = _predict(fits["volume"], off, 1.0)
        w_new = max(vol[0], 1.0)
        point = _project(fits, off)
        bands = {k: _predict(fits[k], off, w_new) for k in LABELS}
        proj.append({"period": key, "offset": off, "shares": {k: round(point[k], 2) for k in LABELS},
                     "lower": {k: round(min(max(bands[k][1], 0.0), 100.0), 2) for k in LABELS},
                     "upper": {k: round(min(max(bands[k][2], 0.0), 100.0), 2) for k in LABELS},
                     "volume": round(max(vol[0], 0.0), 1)})

    fitted = [{"period": p["period"], "shares": {k: round(_project(fits, p["offset"])[k], 2) for k in LABELS}} for p in points]
    return {"history": points, "fitted": fitted, "forecast": proj, "trend": trend, "backtest": backtest(points)}


def backtest(points: list[dict]) -> dict:
    """Hold out the last k periods, fit on the rest, compare against the observed shares. The naive baseline carries
    the last training value forward; the projection is only called reliable when it beats it."""
    n = len(points)
    k = max(1, min(3, n // 4))
    train, test = points[:-k], points[-k:]
    if len(train) < 3:
        return {"holdout_periods": 0, "mae_pp": None, "naive_mae_pp": None, "beats_naive": False}
    fits = _fit_all(train)
    errs, naive = [], []
    for p in test:
        proj = _project(fits, p["offset"])
        for lab in LABELS:
            errs.append(abs(proj[lab] - p["shares"][lab]))
            naive.append(abs(train[-1]["shares"][lab] - p["shares"][lab]))
    mae, nmae = float(np.mean(errs)), float(np.mean(naive))
    return {"holdout_periods": k, "mae_pp": round(mae, 3), "naive_mae_pp": round(nmae, 3), "beats_naive": bool(mae <= nmae)}


# ---------------------------------------------------------------- anomalies and thresholds
def _benjamini_hochberg(p_values: list[float], total_tests: int) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted p-values, monotone and clamped to [0, 1]."""
    m = max(total_tests, len(p_values), 1)
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [1.0] * len(p_values)
    running = 1.0
    for rank_idx in range(len(order) - 1, -1, -1):
        idx = order[rank_idx]
        rank = rank_idx + 1
        running = min(running, p_values[idx] * m / rank)
        adjusted[idx] = round(min(max(running, 0.0), 1.0), 6)
    return adjusted


def compare_to_rest(groups: dict[str, dict], label: str, min_volume: int, z_threshold: float) -> list[dict]:
    """Find groups whose share of `label` differs from all the other groups pooled. groups: {key: {"total", "counts"}}.

    Iterative: the most extreme group is reported and removed, then the rest is tested again. Without this one
    huge outlier drags the pooled reference and makes every normal group look "abnormally low".
    Only groups (and a rest) with at least min_volume reviews are tested.
    Also attaches Benjamini-Hochberg `adjusted_p_value` across the tested groups."""
    pool = dict(groups)
    found = []
    while len(pool) > 1:
        total_all = sum(g["total"] for g in pool.values())
        k_all = sum(g["counts"][label] for g in pool.values())
        best = None
        for key, g in pool.items():
            n1, k1 = g["total"], g["counts"][label]
            n2, k2 = total_all - n1, k_all - k1
            if n1 < min_volume or n2 < min_volume:
                continue
            z, p = two_proportion_z(k1, n1, k2, n2)
            if abs(z) >= z_threshold and (best is None or abs(z) > abs(best["z"])):
                best = {"group": key, "label": label, "n": n1, "share": round(100 * k1 / n1, 2),
                        "rest_share": round(100 * k2 / n2, 2), "z": round(z, 2), "p_value": p}
        if best is None:
            break
        found.append(best)
        del pool[best["group"]]
    if found:
        adj = _benjamini_hochberg([h["p_value"] for h in found], max(len(groups), 1))
        for hit, ap in zip(found, adj):
            hit["adjusted_p_value"] = ap
    return found


# ---------------------------------------------------------------- inverse simulation
def reach_target(counts: dict[str, int], label: str, target_pct: float) -> dict:
    """Smallest number of extra reviews that brings `label` to target_pct of the total.
    Raising the share: add reviews of that label, x = (t*N - c) / (1 - t).
    Lowering it: add reviews of the other classes (split like they are today), y = c/t - N.
    Returns {"direction", "required", "added": {label: n}}; ValueError when the target is unreachable."""
    n, c = sum(counts.values()), counts[label]
    if n == 0:
        raise ValueError("aucune donnée observée")
    t = target_pct / 100
    current = c / n
    if abs(t - current) < 1e-12:
        return {"direction": "none", "required": 0, "added": {k: 0 for k in LABELS}}
    if t > current:
        if t >= 1:
            raise ValueError("100 % est inatteignable en ajoutant des avis")
        x = math.ceil((t * n - c) / (1 - t) - 1e-9)
        return {"direction": "up", "required": x, "added": {k: (x if k == label else 0) for k in LABELS}}
    if t <= 0:
        raise ValueError("0 % est inatteignable en ajoutant des avis")
    y = math.ceil(c / t - n - 1e-9)
    others = {k: counts[k] for k in LABELS if k != label}
    base = sum(others.values())
    added = {k: 0 for k in LABELS}
    if base == 0:
        raise ValueError("aucun autre avis sur lequel répartir l'ajout")
    left = y
    ordered = sorted(others, key=lambda k: -others[k])
    for k in ordered[:-1]:
        added[k] = round(y * others[k] / base)
        left -= added[k]
    added[ordered[-1]] = left
    return {"direction": "down", "required": y, "added": added}


# ---------------------------------------------------------------- Monte-Carlo
def monte_carlo(counts: dict[str, int], batch_size: int, draws: int, negative_boost: float, threshold_pct: float, seed: int = 42) -> dict:
    """Distribution of the NEXT batch and of the combined state.

    Each draw: (1) the true class mix is uncertain because it is estimated from N reviews, so draw it from
    Dirichlet(counts + 1); (2) tilt it (negative_boost multiplies the weight of negatives, then renormalise);
    (3) draw the batch from a Multinomial. Percentiles are empirical over the draws. Seeded: same input, same output."""
    rng = np.random.default_rng(seed)
    base = np.array([counts[k] for k in LABELS], dtype=float)
    mix = rng.dirichlet(base + 1.0, size=draws)
    w = np.array([negative_boost if k == "negatif" else 1.0 for k in LABELS])
    mix = mix * w
    mix /= mix.sum(axis=1, keepdims=True)
    batch = rng.multinomial(batch_size, mix).astype(float)
    total = base.sum()
    combined = (base + batch) / (total + batch_size) * 100
    batch_share = batch / batch_size * 100

    def q(a: np.ndarray) -> dict[str, list[float]]:
        pcts = np.percentile(a, [2.5, 50.0, 97.5], axis=0)
        return {k: [round(float(pcts[j, i]), 2) for j in range(3)] for i, k in enumerate(LABELS)}
    neg = LABELS.index("negatif")
    return {"batch_share_p2_5_p50_p97_5": q(batch_share), "combined_share_p2_5_p50_p97_5": q(combined),
            "expected_batch_counts": {k: int(round(float(batch[:, i].mean()))) for i, k in enumerate(LABELS)},
            "prob_batch_negative_above_threshold": round(float((batch_share[:, neg] > threshold_pct).mean()), 4),
            "prob_combined_negative_above_threshold": round(float((combined[:, neg] > threshold_pct).mean()), 4)}
