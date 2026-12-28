"""Evaluate soft-voting ensembles of sentiment-v2, sentiment-v4, and sentiment-logreg-v4
on the 6 leak-free test sets from evaluate_fair.py.

Usage:
    python eval_soft_vote.py
Saves results to avis-clients/docs/soft_vote_eval.json.
"""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore")

from avis_nlp.predictor import SentimentPredictor  # noqa: E402
from common import MODELS  # noqa: E402
from evaluate_fair import LABELS, load_eval_sets  # noqa: E402

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
MODEL_NAMES = ["sentiment-v2", "sentiment-v4", "sentiment-logreg-v4"]
WEIGHT_CANDIDATES = {
    "equal (1/3, 1/3, 1/3)": [1 / 3, 1 / 3, 1 / 3],
    "balanced_v4 (0.30, 0.25, 0.45)": [0.30, 0.25, 0.45],
    "v4_only_equal (0.00, 0.50, 0.50)": [0.00, 0.50, 0.50],
    "logreg_v4_heavy (0.20, 0.20, 0.60)": [0.20, 0.20, 0.60],
}


def predict_proba_matrix(model: SentimentPredictor, texts: list[str], chunk: int = 4000) -> np.ndarray:
    rows = []
    for i in range(0, len(texts), chunk):
        for r in model.predict(texts[i:i + chunk]):
            s = r["scores"]
            rows.append([s[label] for label in LABELS])
    return np.asarray(rows, dtype=np.float32)


def metrics_from_proba(y_true: list[str], proba: np.ndarray) -> dict:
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

    for mname in MODEL_NAMES:
        print(f"Scoring probabilities for {mname}...", flush=True)
        model = SentimentPredictor(MODELS, mname)
        for sname, (df, _) in sets.items():
            probs[sname][mname] = predict_proba_matrix(model, df["text"].tolist())

    results: dict[str, dict] = {}
    for mname in MODEL_NAMES:
        results[mname] = {sname: metrics_from_proba(labels[sname], probs[sname][mname]) for sname in sets}

    for ename, w in WEIGHT_CANDIDATES.items():
        results[ename] = {}
        for sname in sets:
            blend = sum(wi * probs[sname][m] for wi, m in zip(w, MODEL_NAMES))
            results[ename][sname] = metrics_from_proba(labels[sname], blend)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out = DOCS_DIR / "soft_vote_eval.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SOFT-VOTING EVALUATION (100% UNSEEN / LEAK-FREE) ===")
    header = f"{'Model / Ensemble':<36} {'gen F1':>7} {'arab F1':>8} {'unseen':>7} {'amz F1':>7} {'neu_FR':>7} {'neu_DA':>7}"
    print(header)
    print("-" * len(header))
    for k, r in results.items():
        print(
            f"{k:<36} "
            f"{r['general']['macro_f1']:>7.4f} "
            f"{r['arabizi_test']['macro_f1']:>8.4f} "
            f"{r['unseen_vocab']['macro_f1']:>7.4f} "
            f"{r['amazon_balanced_test']['macro_f1']:>7.4f} "
            f"{r['neutral_fr']['recall']['neutre']:>7.3f} "
            f"{r['neutral_darija']['recall']['neutre']:>7.3f}"
        )
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
