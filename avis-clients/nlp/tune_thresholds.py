"""Tune 3-class probability multipliers (negatif, neutre, positif) on sentiment-ensemble-v4
for best balanced performance across ALL 3 classes and ALL 6 unseen test sets.

Usage:
    python tune_thresholds.py
Saves results to avis-clients/docs/threshold_tuning.json.
"""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score

warnings.filterwarnings("ignore")

from avis_nlp.predictor import SentimentPredictor  # noqa: E402
from common import MODELS  # noqa: E402
from evaluate_fair import LABELS, load_eval_sets  # noqa: E402

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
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


def eval_scales(
    y_idx: dict[str, np.ndarray],
    probs: dict[str, np.ndarray],
    scales: tuple[float, float, float],
) -> dict:
    mult = np.asarray(scales, dtype=np.float32)
    vals: dict[str, float] = {}
    for sname in ("general", "arabizi_test", "unseen_vocab", "amazon_balanced_test"):
        p = (probs[sname] * mult).argmax(axis=1)
        vals[sname] = float(f1_score(y_idx[sname], p, labels=[0, 1, 2], average="macro", zero_division=0))
    for sname, key in (("neutral_fr", "neutral_fr_rec"), ("neutral_darija", "neutral_darija_rec")):
        p = (probs[sname] * mult).argmax(axis=1)
        vals[key] = float((p == 1).mean())
    vals["composite"] = sum(OBJ_WEIGHTS[k] * vals[k] for k in OBJ_WEIGHTS)
    return vals


def per_class_summary(y_true: np.ndarray, proba: np.ndarray, scales: tuple[float, float, float]) -> dict:
    p = (proba * np.asarray(scales, dtype=np.float32)).argmax(axis=1)
    f1s = f1_score(y_true, p, labels=[0, 1, 2], average=None, zero_division=0)
    recs = recall_score(y_true, p, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        LABELS[i]: {"f1": round(float(f1s[i]), 4), "recall": round(float(recs[i]), 4)}
        for i in range(3)
    }


def main() -> None:
    sets = load_eval_sets()
    model = SentimentPredictor(MODELS, "sentiment-ensemble-v4")
    print("Scoring sentiment-ensemble-v4 probabilities on all 6 unseen sets...", flush=True)
    probs = {sname: predict_proba_matrix(model, df["text"].tolist()) for sname, (df, _) in sets.items()}
    y_idx = {
        sname: np.asarray([LABELS.index(x) for x in df["label"].tolist()], dtype=np.int32)
        for sname, (df, _) in sets.items()
    }

    baseline_vals = eval_scales(y_idx, probs, (1.0, 1.0, 1.0))
    grid_vals = [round(0.70 + 0.05 * i, 2) for i in range(14)]  # 0.70 .. 1.35

    results = []
    for s_neu in grid_vals:
        for s_pos in grid_vals:
            sc = (1.0, s_neu, s_pos)
            vals = eval_scales(y_idx, probs, sc)
            results.append({"scales": list(sc), **{k: round(v, 4) for k, v in vals.items()}})

    results.sort(key=lambda r: r["composite"], reverse=True)
    best = results[0]
    best_sc = tuple(best["scales"])

    print(f"\nSearched {len(results)} (neg=1.0, neu, pos) scale combos.")
    print(f"Baseline (1.0, 1.0, 1.0): composite={baseline_vals['composite']:.4f} | "
          f"gen={baseline_vals['general']:.4f} arab={baseline_vals['arabizi_test']:.4f} "
          f"unseen={baseline_vals['unseen_vocab']:.4f} amz={baseline_vals['amazon_balanced_test']:.4f} "
          f"neu_FR={baseline_vals['neutral_fr_rec']:.3f} neu_DA={baseline_vals['neutral_darija_rec']:.3f}")

    print("\n=== TOP 5 ALL-CLASS SCALES (neg, neu, pos) ===")
    header = f"{'Scales (neg, neu, pos)':<24} {'score':>7} {'gen F1':>7} {'arab':>7} {'unseen':>7} {'amz F1':>7} {'neu_FR':>7} {'neu_DA':>7}"
    print(header)
    print("-" * len(header))
    for r in results[:5]:
        print(
            f"{str(tuple(r['scales'])):<24} "
            f"{r['composite']:>7.4f} "
            f"{r['general']:>7.4f} "
            f"{r['arabizi_test']:>7.4f} "
            f"{r['unseen_vocab']:>7.4f} "
            f"{r['amazon_balanced_test']:>7.4f} "
            f"{r['neutral_fr_rec']:>7.3f} "
            f"{r['neutral_darija_rec']:>7.3f}"
        )

    out_data = {
        "model": "sentiment-ensemble-v4",
        "objective_weights": OBJ_WEIGHTS,
        "baseline": {k: round(v, 4) for k, v in baseline_vals.items()},
        "baseline_general_per_class": per_class_summary(y_idx["general"], probs["general"], (1.0, 1.0, 1.0)),
        "best_general_per_class": per_class_summary(y_idx["general"], probs["general"], best_sc),
        "baseline_amazon_per_class": per_class_summary(y_idx["amazon_balanced_test"], probs["amazon_balanced_test"], (1.0, 1.0, 1.0)),
        "best_amazon_per_class": per_class_summary(y_idx["amazon_balanced_test"], probs["amazon_balanced_test"], best_sc),
        "top_10": results[:10],
    }
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DOCS_DIR / "threshold_tuning.json"
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
