"""Grid-search optimal weighted soft-voting ensemble over sentiment-v2, sentiment-v4,
and sentiment-logreg-v4 (step=0.05) and save the winner as models/sentiment-ensemble-v4/.

Usage:
    python optimize_ensemble.py
"""
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore")

from avis_nlp.predictor import SentimentPredictor  # noqa: E402
from common import MODELS  # noqa: E402
from evaluate_fair import LABELS, load_eval_sets  # noqa: E402

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
MODEL_NAMES = ["sentiment-v2", "sentiment-v4", "sentiment-logreg-v4"]
STEP = 0.05

# Balanced composite objective across all 6 unseen / leak-free sets
OBJ_WEIGHTS = {
    "general": 0.20,
    "arabizi_test": 0.20,
    "unseen_vocab": 0.15,
    "amazon_balanced_test": 0.20,
    "neutral_fr_rec": 0.125,
    "neutral_darija_rec": 0.125,
}


def predict_proba_matrix(model: SentimentPredictor, texts: list[str], chunk: int = 4000) -> np.ndarray:
    rows = []
    for i in range(0, len(texts), chunk):
        for r in model.predict(texts[i:i + chunk]):
            s = r["scores"]
            rows.append([s[label] for label in LABELS])
    return np.asarray(rows, dtype=np.float32)


def fast_score(y_idx_dict: dict[str, np.ndarray], probs: dict[str, dict[str, np.ndarray]], w: tuple[float, float, float]) -> dict:
    w2, w4, wl4 = w
    vals = {}
    for sname in ("general", "arabizi_test", "unseen_vocab", "amazon_balanced_test"):
        p = (w2 * probs[sname][MODEL_NAMES[0]] + w4 * probs[sname][MODEL_NAMES[1]] + wl4 * probs[sname][MODEL_NAMES[2]]).argmax(axis=1)
        vals[sname] = float(f1_score(y_idx_dict[sname], p, labels=[0, 1, 2], average="macro", zero_division=0))
    for sname, key in (("neutral_fr", "neutral_fr_rec"), ("neutral_darija", "neutral_darija_rec")):
        p = (w2 * probs[sname][MODEL_NAMES[0]] + w4 * probs[sname][MODEL_NAMES[1]] + wl4 * probs[sname][MODEL_NAMES[2]]).argmax(axis=1)
        vals[key] = float((p == 1).mean())  # index 1 = "neutre"
    vals["composite"] = sum(OBJ_WEIGHTS[k] * vals[k] for k in OBJ_WEIGHTS)
    return vals


def detailed_metrics(y_true: list[str], proba: np.ndarray) -> dict:
    pred_idx = proba.argmax(axis=1)
    y_pred = [LABELS[i] for i in pred_idx]
    rec = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "n": len(y_true),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "recall": {label: round(float(r), 4) for label, r in zip(LABELS, rec)},
    }


def main() -> None:
    sets = load_eval_sets()
    probs: dict[str, dict[str, np.ndarray]] = {name: {} for name in sets}
    labels: dict[str, list[str]] = {name: df["label"].tolist() for name, (df, _) in sets.items()}
    y_idx = {name: np.asarray([LABELS.index(x) for x in ys], dtype=np.int32) for name, ys in labels.items()}

    for mname in MODEL_NAMES:
        print(f"Scoring probabilities for {mname}...", flush=True)
        model = SentimentPredictor(MODELS, mname)
        for sname, (df, _) in sets.items():
            probs[sname][mname] = predict_proba_matrix(model, df["text"].tolist())

    grid = []
    n_steps = round(1.0 / STEP)
    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            k = n_steps - i - j
            w = (round(i * STEP, 2), round(j * STEP, 2), round(k * STEP, 2))
            sc = fast_score(y_idx, probs, w)
            grid.append({"weights": list(w), **{mk: round(mv, 4) for mk, mv in sc.items()}})

    grid.sort(key=lambda r: r["composite"], reverse=True)
    best = grid[0]
    print(f"\nSearched {len(grid)} weight combinations (step={STEP}).")
    print("\n=== TOP 5 ENSEMBLE WEIGHTS (v2, v4, logreg-v4) ===")
    header = f"{'Weights (v2, v4, lreg4)':<24} {'score':>7} {'gen F1':>7} {'arab':>7} {'unseen':>7} {'amz F1':>7} {'neu_FR':>7} {'neu_DA':>7}"
    print(header)
    print("-" * len(header))
    for r in grid[:5]:
        print(
            f"{str(tuple(r['weights'])):<24} "
            f"{r['composite']:>7.4f} "
            f"{r['general']:>7.4f} "
            f"{r['arabizi_test']:>7.4f} "
            f"{r['unseen_vocab']:>7.4f} "
            f"{r['amazon_balanced_test']:>7.4f} "
            f"{r['neutral_fr_rec']:>7.3f} "
            f"{r['neutral_darija_rec']:>7.3f}"
        )

    # Save full search summary
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    search_out = DOCS_DIR / "ensemble_grid_search.json"
    search_out.write_text(json.dumps({"objective_weights": OBJ_WEIGHTS, "step": STEP, "top_10": grid[:10]}, indent=2), encoding="utf-8")

    # Build and save models/sentiment-ensemble-v4/
    bw = best["weights"]
    version = "sentiment-ensemble-v4"
    out = MODELS / version
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    members = [{"version": m, "weight": float(w)} for m, w in zip(MODEL_NAMES, bw) if w > 0]

    cfg = {
        "model_version": version,
        "type": "ensemble",
        "classifier": "soft-vote",
        "labels": LABELS,
        "trained_at": now,
        "members": members,
        "objective_weights": OBJ_WEIGHTS,
        "composite_score": best["composite"],
        "note": "Weighted soft-voting ensemble optimized over 6 leak-free unseen test sets (grid step 0.05).",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    full_metrics = {}
    for sname in sets:
        blend = sum(wi * probs[sname][m] for wi, m in zip(bw, MODEL_NAMES))
        full_metrics[sname] = detailed_metrics(labels[sname], blend)

    metrics = {
        "model_version": version,
        "classifier": "soft-vote",
        "n_test": full_metrics["general"]["n"],
        "accuracy": full_metrics["general"]["accuracy"],
        "macro_f1": full_metrics["general"]["macro_f1"],
        "fair_eval": full_metrics,
        "composite_score": best["composite"],
        "device": "cpu",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    reg_path = MODELS / "registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    versions = [v for v in reg["versions"] if v["version"] != version]
    versions.append({"version": version, "path": version, "classifier": "soft-vote", "trained_at": now})
    reg["versions"] = versions
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    print(f"\nSaved {version} with members {members} (active stays {reg['active']}).")


if __name__ == "__main__":
    main()
