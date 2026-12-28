"""Fair side-by-side evaluation across general, arabizi, unseen lexicon, and neutral FR/Darija sets.

Usage:
    python evaluate_fair.py sentiment-v1 sentiment-v2 sentiment-logreg-v2 sentiment-v3 sentiment-svm-v3

Saves results to avis-clients/docs/fair_eval.json (does not overwrite darija_eval.json).
Note: neutral_fr and neutral_darija rows were seen by v3 models during training, so they are
explicitly flagged as `in_v3_train` when reporting. For leak-free v4 training, hold out a
dedicated split before retraining.
"""
import json
import random
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore")

from arabizi import is_arabic, to_arabizi  # noqa: E402
from avis_nlp.predictor import SentimentPredictor  # noqa: E402
from common import MODELS, load_splits  # noqa: E402
import darija_seed  # noqa: E402

NLP_DIR = Path(__file__).resolve().parent
DOCS_DIR = NLP_DIR.parent / "docs"
LABELS = ["negatif", "neutre", "positif"]


def predict_labels(model: SentimentPredictor, texts: list[str], chunk: int = 4000) -> list[str]:
    out: list[str] = []
    for i in range(0, len(texts), chunk):
        out.extend(r["label"] for r in model.predict(texts[i:i + chunk]))
    return out


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    rec = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "n": len(y_true),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "recall": {label: round(float(r), 4) for label, r in zip(LABELS, rec)},
    }


def load_eval_sets(neutral_fr_sample: int = 2000) -> dict[str, tuple[pd.DataFrame, str]]:
    _, _, test, _, _ = load_splits()
    rng = random.Random(99)
    dar = test[test["language"].isin(["darija", "darija_or_msa"]) & test["text"].map(is_arabic)]
    dar = dar.sample(min(4000, len(dar)), random_state=99)
    arabizi_df = pd.DataFrame({
        "text": [to_arabizi(t, rng) for t in dar["text"]],
        "label": dar["label"].values,
    })
    unseen_df = pd.DataFrame(darija_seed.make_rows("heldout"))[["text", "label"]]

    sets: dict[str, tuple[pd.DataFrame, str]] = {
        "general": (test[["text", "label"]], "unseen_all"),
        "arabizi_test": (arabizi_df, "unseen_all"),
        "unseen_vocab": (unseen_df, "unseen_all"),
    }

    fair_test_dir = NLP_DIR / "fair_test"
    amz_test_path = fair_test_dir / "amazon_balanced_test.csv"
    if amz_test_path.exists():
        amz_test = pd.read_csv(amz_test_path, keep_default_na=False)
        sets["amazon_balanced_test"] = (amz_test[["text", "label"]], "unseen_for_v4_plus")

    neu_fr_path = fair_test_dir / "neutral_fr_test.csv"
    if neu_fr_path.exists():
        neu_fr = pd.read_csv(neu_fr_path, keep_default_na=False)
        sets["neutral_fr"] = (neu_fr[["text", "label"]], "unseen_all")
    else:
        neu_fr_fallback = NLP_DIR / "neutral_reviews.csv"
        if neu_fr_fallback.exists():
            neu_fr = pd.read_csv(neu_fr_fallback, keep_default_na=False)
            neu_fr = neu_fr[(neu_fr["label"] == "neutre") & (neu_fr["text"].str.strip() != "")]
            if len(neu_fr) > neutral_fr_sample:
                neu_fr = neu_fr.sample(neutral_fr_sample, random_state=42)
            sets["neutral_fr"] = (neu_fr[["text", "label"]], "in_v3_train")

    neu_dar_path = fair_test_dir / "darija_neutral_test.csv"
    if neu_dar_path.exists():
        neu_dar = pd.read_csv(neu_dar_path, keep_default_na=False)
        sets["neutral_darija"] = (neu_dar[["text", "label"]], "unseen_for_v4_plus")
    else:
        neu_dar_fallback = NLP_DIR / "darija_neutral_reviews.csv"
        if neu_dar_fallback.exists():
            neu_dar = pd.read_csv(neu_dar_fallback, keep_default_na=False)
            neu_dar = neu_dar[(neu_dar["label"] == "neutre") & (neu_dar["text"].str.strip() != "")]
            sets["neutral_darija"] = (neu_dar[["text", "label"]], "in_v3_train")

    return sets


def main(versions: list[str]) -> None:
    if not versions:
        versions = ["sentiment-v1", "sentiment-v2", "sentiment-logreg-v2", "sentiment-v3", "sentiment-svm-v3"]
    sets = load_eval_sets()
    results: dict[str, dict] = {"_meta": {name: {"n": len(df), "status": status} for name, (df, status) in sets.items()}}

    for v in versions:
        print(f"Evaluating {v}...", flush=True)
        model = SentimentPredictor(MODELS, v)
        res = {}
        for name, (df, status) in sets.items():
            preds = predict_labels(model, df["text"].tolist())
            m = compute_metrics(df["label"].tolist(), preds)
            m["status"] = status
            res[name] = m
        results[v] = res

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DOCS_DIR / "fair_eval.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== FAIR EVALUATION SUMMARY ===")
    header = f"{'Model':<22} {'general F1':>10} {'arabizi F1':>10} {'unseen F1':>10} {'amz F1':>8} {'neu_FR rec':>10} {'neu_DA rec':>10}"
    print(header)
    print("-" * len(header))
    for v in versions:
        r = results[v]
        amz_f1 = f"{r['amazon_balanced_test']['macro_f1']:.4f}" if "amazon_balanced_test" in r else "n/a"
        neu_fr = f"{r['neutral_fr']['recall']['neutre']:.3f}" if "neutral_fr" in r else "n/a"
        neu_da = f"{r['neutral_darija']['recall']['neutre']:.3f}" if "neutral_darija" in r else "n/a"
        print(
            f"{v:<22} "
            f"{r['general']['macro_f1']:>10.4f} "
            f"{r['arabizi_test']['macro_f1']:>10.4f} "
            f"{r['unseen_vocab']['macro_f1']:>10.4f} "
            f"{amz_f1:>8} "
            f"{neu_fr:>10} "
            f"{neu_da:>10}"
        )
    print(f"\nSaved to {out_path}")
    print("Note: Check `_meta` in fair_eval.json for leak-free status per test set.")


if __name__ == "__main__":
    main(sys.argv[1:])
