"""Pure-statistics tests: known textbook values, no database, no HTTP."""
import random

import pytest

from app.services import twin_engine as eng


def test_wilson_known_values():
    assert eng.wilson(0, 0) == (0.0, 0.0)
    lo, hi = eng.wilson(50, 100)
    assert (lo, hi) == pytest.approx((40.38, 59.62), abs=0.01)
    lo, hi = eng.wilson(0, 10)  # never below 0 even with zero successes
    assert lo == 0.0 and hi == pytest.approx(27.75, abs=0.01)
    lo, hi = eng.wilson(10, 10)
    assert hi == 100.0 and lo == pytest.approx(72.25, abs=0.01)


def test_wilson_narrows_with_volume():
    w_small = eng.wilson(5, 10)
    w_big = eng.wilson(500, 1000)
    assert (w_big[1] - w_big[0]) < (w_small[1] - w_small[0])


def test_two_proportion_z():
    z, p = eng.two_proportion_z(50, 100, 50, 100)
    assert z == 0 and p == pytest.approx(1.0)
    z, p = eng.two_proportion_z(60, 100, 40, 100)
    assert z == pytest.approx(2.828, abs=0.001) and p == pytest.approx(0.00468, abs=0.0001)
    assert eng.two_proportion_z(0, 0, 5, 10) == (0.0, 1.0)
    assert eng.two_proportion_z(0, 10, 0, 10) == (0.0, 1.0)  # no variance


def test_reach_target_up_is_exact():
    counts = {"positif": 50, "neutre": 20, "negatif": 30}
    r = eng.reach_target(counts, "negatif", 50)
    assert r["direction"] == "up" and r["required"] == 40  # (30+40)/(100+40) = 50 %
    # rounding up: the target is reached, and one review fewer would miss it
    for target in (31, 37.5, 62.3, 90):
        r = eng.reach_target(counts, "negatif", target)
        n = 100 + r["required"]
        assert (30 + r["required"]) / n * 100 >= target - 1e-9
        assert (30 + r["required"] - 1) / (n - 1) * 100 < target


def test_reach_target_down_spreads_over_other_classes():
    counts = {"positif": 50, "neutre": 20, "negatif": 30}
    r = eng.reach_target(counts, "negatif", 20)
    assert r["direction"] == "down" and r["required"] == 50  # 30 / 150 = 20 %
    assert sum(r["added"].values()) == 50 and r["added"]["negatif"] == 0
    assert r["added"]["positif"] > r["added"]["neutre"]  # split like the current mix


def test_reach_target_edge_cases():
    counts = {"positif": 50, "neutre": 20, "negatif": 30}
    assert eng.reach_target(counts, "negatif", 30)["required"] == 0
    with pytest.raises(ValueError):
        eng.reach_target(counts, "negatif", 100)
    with pytest.raises(ValueError):
        eng.reach_target({"positif": 0, "neutre": 0, "negatif": 0}, "negatif", 50)
    with pytest.raises(ValueError):  # nothing else to dilute with
        eng.reach_target({"positif": 0, "neutre": 0, "negatif": 10}, "negatif", 50)


def _points(n, neg0=40.0, step=2.0, noise=0.0, seed=1, total=200, gaps=()):
    rnd = random.Random(seed)
    pts, off = [], 0
    for i in range(n):
        off += 1 + (gaps[i] if i < len(gaps) else 0) if i else 0
        neg = neg0 + step * i + rnd.uniform(-noise, noise)
        pos = 60 - neg - 20 if neg < 40 else 40 - (neg - 40)
        neu = 100 - neg - pos
        pts.append({"period": f"p{i}", "offset": off, "total": total, "shares": {"positif": pos, "neutre": neu, "negatif": neg}})
    return pts


def test_forecast_recovers_a_linear_trend():
    pts = _points(10, noise=0.0)
    out = eng.forecast(pts, 3, ["f1", "f2", "f3"])
    assert out["trend"]["negatif"]["slope_pp_per_period"] == pytest.approx(2.0, abs=1e-6)
    assert out["trend"]["negatif"]["significant"] is True
    # next periods continue the line: 40 + 2*10 = 60, 62, 64
    assert [f["shares"]["negatif"] for f in out["forecast"]] == pytest.approx([60, 62, 64], abs=0.05)
    for f in out["forecast"]:
        assert sum(f["shares"].values()) == pytest.approx(100, abs=0.05)
        assert f["lower"]["negatif"] <= f["shares"]["negatif"] <= f["upper"]["negatif"]
    assert out["backtest"]["beats_naive"] is True


def test_forecast_noisy_trend_has_wider_bands_and_flat_is_not_significant():
    clean = eng.forecast(_points(12, noise=0.0), 1, ["f"])["forecast"][0]
    noisy = eng.forecast(_points(12, noise=3.0, seed=7), 1, ["f"])["forecast"][0]
    assert (noisy["upper"]["negatif"] - noisy["lower"]["negatif"]) > (clean["upper"]["negatif"] - clean["lower"]["negatif"])
    flat = eng.forecast(_points(12, step=0.0, noise=1.0, seed=3, neg0=30.0), 2, ["a", "b"])
    assert flat["trend"]["negatif"]["significant"] is False


def test_forecast_projection_stays_valid_far_out():
    out = eng.forecast(_points(10), 30, [f"f{i}" for i in range(30)])  # the line would exceed 100 %
    for f in out["forecast"]:
        assert all(0 <= v <= 100 for v in f["shares"].values())
        assert sum(f["shares"].values()) == pytest.approx(100, abs=0.2)
        assert f["volume"] >= 0


def test_forecast_respects_gaps_in_the_calendar():
    pts = _points(8, gaps=(0, 0, 2, 0, 0, 3, 0, 0))  # holes of 2 and 3 missing periods
    offs = [p["offset"] for p in pts]
    assert offs[2] - offs[1] == 3 and offs[5] - offs[4] == 4
    out = eng.forecast(pts, 1, ["f"])
    assert out["trend"]["negatif"]["slope_pp_per_period"] < 2.0  # same y-steps stretched over more calendar time


def test_forecast_needs_history():
    with pytest.raises(ValueError):
        eng.forecast(_points(eng.MIN_FORECAST_PERIODS - 1), 3, ["a", "b", "c"])


def test_compare_to_rest_flags_only_real_outliers():
    base = lambda n, neg: {"total": n, "counts": {"positif": n - neg, "neutre": 0, "negatif": neg}}  # noqa: E731
    groups = {"a": base(200, 60), "b": base(200, 62), "c": base(200, 58), "odd": base(200, 150)}
    hits = eng.compare_to_rest(groups, "negatif", 30, 3.0)
    assert [h["group"] for h in hits] == ["odd"] and hits[0]["z"] > 3
    assert eng.compare_to_rest(groups, "negatif", 500, 3.0) == []  # too small to test
    assert eng.compare_to_rest({k: v for k, v in groups.items() if k != "odd"}, "negatif", 30, 3.0) == []
    two = dict(groups, odd2=base(200, 20))  # one far above and one far below are both reported, strongest first
    assert {h["group"] for h in eng.compare_to_rest(two, "negatif", 30, 3.0)} == {"odd", "odd2"}
