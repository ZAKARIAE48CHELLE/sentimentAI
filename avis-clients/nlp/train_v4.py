"""Train sentiment-v4 (calibrated LinearSVC) and sentiment-logreg-v4 (LogisticRegression) leak-free.

Combines:
- Base train.csv (artifacts/data/train.csv)
- v2 Arabizi transliterated Darija rows + darija_seed lexicon (SEED_WEIGHT=3.0)
- Optional user feedback (feedback_export.csv)
- v3 neutral FR/EN & Darija datasets from fair_train/ ONLY (zero overlap with fair_test/)

Writes:
    avis-clients/models/sentiment-v4/       (calibrated LinearSVC)
    avis-clients/models/sentiment-logreg-v4/ (LogisticRegression)
Appends both to avis-clients/models/registry.json WITHOUT changing `active`.
"""
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from arabizi import is_arabic, to_arabizi
from avis_nlp.preprocess import normalize_v2
from common import DATA, MODELS, load_splits, sha256
import darija_seed

T0 = time.time()
NLP_DIR = Path(__file__).resolve().parent
FAIR_TRAIN = NLP_DIR / "fair_train"
AMAZON_TRAIN = FAIR_TRAIN / "amazon_balanced_train.csv"
DARIJA_NEU_TRAIN = FAIR_TRAIN / "darija_neutral_train.csv"
FEEDBACK = MODELS.parent / "feedback_export.csv"

SEED_WEIGHT = 3.0
AMAZON_WEIGHT = 0.5   # gentle weight so neutral/FR Amazon helps without overpowering general test.csv
DARIJA_NEU_WEIGHT = 2.0  # small dataset (~2.2k rows), modest boost for real Darija neutral
LABEL_ORDER = ["negatif", "neutre", "positif"]
GRID = {"svm": [0.25, 0.5, 1.0], "logreg": [2.0, 4.0, 8.0]}


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def build_augmentation(train: pd.DataFrame, blocked: set[str]) -> tuple[pd.DataFrame, np.ndarray, dict]:
    rng = random.Random(7)
    parts: list[pd.DataFrame] = []
    weights: list[np.ndarray] = []
    counts: dict[str, int] = {}

    # 1. v2 Arabizi transliterations (train only)
    dar = train[train["language"].isin(["darija", "darija_or_msa"]) & train["text"].map(is_arabic)]
    translit = pd.DataFrame({
        "text": [to_arabizi(t, rng) for t in dar["text"]],
        "label": dar["label"].values,
        "source": "arabizi_translit",
    })
    parts.append(translit)
    weights.append(np.ones(len(translit), dtype=float))
    counts["arabizi_translit"] = len(translit)

    # 2. v2 Darija seed lexicon (train split only; heldout never touches training)
    seed = pd.DataFrame(darija_seed.make_rows("train"))[["text", "label"]]
    seed["source"] = "darija_seed_train"
    parts.append(seed)
    weights.append(np.full(len(seed), SEED_WEIGHT, dtype=float))
    counts["darija_seed_train"] = len(seed)

    # 3. Optional user feedback
    if FEEDBACK.exists():
        fb = pd.read_csv(FEEDBACK, keep_default_na=False)
        fb = fb[fb["label"].isin(LABEL_ORDER) & (fb["text"].astype(str).str.strip() != "")]
        if len(fb):
            fb_df = pd.DataFrame({"text": fb["text"], "label": fb["label"], "source": "user_feedback"})
            parts.append(fb_df)
            weights.append(np.ones(len(fb_df), dtype=float))
            counts["user_feedback"] = len(fb_df)

    # 4. Leak-free neutral FR/EN Amazon balanced (from fair_train/)
    if not AMAZON_TRAIN.exists():
        raise FileNotFoundError(f"Missing {AMAZON_TRAIN}. Run build_fair_split.py first.")
    amz = pd.read_csv(AMAZON_TRAIN, keep_default_na=False)
    amz = amz[amz["label"].isin(LABEL_ORDER) & (amz["text"].astype(str).str.strip() != "")]
    amz = amz[~amz["text"].astype(str).map(normalize_v2).isin(blocked)]
    amz_df = pd.DataFrame({"text": amz["text"], "label": amz["label"], "source": "amazon_balanced_train"})
    parts.append(amz_df)
    weights.append(np.full(len(amz_df), AMAZON_WEIGHT, dtype=float))
    counts["amazon_balanced_train"] = len(amz_df)

    # 5. Leak-free Darija neutral (from fair_train/)
    if not DARIJA_NEU_TRAIN.exists():
        raise FileNotFoundError(f"Missing {DARIJA_NEU_TRAIN}. Run build_fair_split.py first.")
    dneu = pd.read_csv(DARIJA_NEU_TRAIN, keep_default_na=False)
    dneu = dneu[(dneu["label"] == "neutre") & (dneu["text"].astype(str).str.strip() != "")]
    dneu = dneu[~dneu["text"].astype(str).map(normalize_v2).isin(blocked)]
    dneu_df = pd.DataFrame({"text": dneu["text"], "label": "neutre", "source": "darija_neutral_train"})
    parts.append(dneu_df)
    weights.append(np.full(len(dneu_df), DARIJA_NEU_WEIGHT, dtype=float))
    counts["darija_neutral_train"] = len(dneu_df)

    return pd.concat(parts, ignore_index=True), np.concatenate(weights), counts


def make_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(
            preprocessor=normalize_v2, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
            min_df=2, max_df=0.95, max_features=150_000, sublinear_tf=True,
        )),
        ("char", TfidfVectorizer(
            preprocessor=normalize_v2, analyzer="char_wb", ngram_range=(2, 5),
            min_df=2, max_df=0.95, max_features=250_000, sublinear_tf=True,
        )),
    ])


def make_clf(kind: str, C: float):
    if kind == "svm":
        return CalibratedClassifierCV(
            LinearSVC(C=C, class_weight="balanced", random_state=42),
            method="sigmoid", cv=3,
        )
    return LogisticRegression(C=C, max_iter=1000, class_weight="balanced", random_state=42)


def main() -> None:
    train, val, test, leak, sizes = load_splits()
    blocked = set(val["text"].astype(str).map(normalize_v2)) | set(test["text"].astype(str).map(normalize_v2))
    aug, aug_w, aug_counts = build_augmentation(train, blocked)

    full = pd.concat([train[["text", "label"]], aug[["text", "label"]]], ignore_index=True)
    weights = np.r_[np.ones(len(train), dtype=float), aug_w]
    log(f"splits {sizes} | aug {aug_counts} -> train total {len(full)}")

    feats = make_features()
    Xtr = feats.fit_transform(full["text"])
    Xva = feats.transform(val["text"])
    Xte = feats.transform(test["text"])
    log(f"features fitted: {Xtr.shape}")

    y_tr = np.asarray(full["label"])
    sub = np.random.RandomState(42).choice(Xtr.shape[0], size=min(100_000, Xtr.shape[0]), replace=False)

    tuning: dict[str, dict[str, float]] = {}
    best_c: dict[str, float] = {}
    for kind, grid in GRID.items():
        tuning[kind] = {}
        for C in grid:
            clf = make_clf(kind, C).fit(Xtr[sub], y_tr[sub], sample_weight=weights[sub])
            f1 = f1_score(val["label"], clf.predict(Xva), average="macro")
            tuning[kind][str(C)] = round(float(f1), 4)
            log(f"tune {kind} C={C} val macroF1={f1:.4f}")
        best_c[kind] = float(max(grid, key=lambda c: tuning[kind][str(c)]))

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    registry_path = MODELS / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    version_map = {"svm": "sentiment-v4", "logreg": "sentiment-logreg-v4"}

    for kind, version in version_map.items():
        C = best_c[kind]
        log(f"fitting final {version} ({kind}, C={C})...")
        clf = make_clf(kind, C).fit(Xtr, y_tr, sample_weight=weights)
        val_pred = clf.predict(Xva)
        val_f1 = float(f1_score(val["label"], val_pred, average="macro"))
        test_pred = clf.predict(Xte)
        test_f1 = float(f1_score(test["label"], test_pred, average="macro"))
        test_acc = float(accuracy_score(test["label"], test_pred))
        log(f"{version} done: val_f1={val_f1:.4f} | test_acc={test_acc:.4f} | test_f1={test_f1:.4f}")

        out = MODELS / version
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(Pipeline([("features", feats), ("clf", clf)]), out / "pipeline.joblib", compress=3)

        cfg = {
            "model_version": version,
            "labels": LABEL_ORDER,
            "trained_at": now,
            "sklearn_version": sklearn.__version__,
            "classifier": kind,
            "preprocess": "normalize_v2",
            "hyperparameters": {
                "C": C,
                "class_weight": "balanced",
                "seed_weight": SEED_WEIGHT,
                "amazon_weight": AMAZON_WEIGHT,
                "darija_neutral_weight": DARIJA_NEU_WEIGHT,
                "word_tfidf": "1-2 grams, min_df 2, max_df 0.95, max_features 150000, sublinear",
                "char_tfidf": "char_wb 2-5, min_df 2, max_df 0.95, max_features 250000, sublinear",
                "calibration": "sigmoid cv=3" if kind == "svm" else None,
            },
            "selection": {"metric": "val macro F1", "tuning_on": f"{len(sub)} train rows", "grid": tuning},
            "augmentation": aug_counts,
            "data": {"train.csv": sha256(DATA / "train.csv"), "test.csv": sha256(DATA / "test.csv")},
            "split_sizes": sizes,
            "leakage_removed": leak,
            "leak_free_fair_train": True,
        }
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        metrics = {
            "model_version": version,
            "classifier": kind,
            "n_test": len(test),
            "accuracy": round(test_acc, 4),
            "macro_f1": round(test_f1, 4),
            "val_macro_f1": round(val_f1, 4),
            "device": "cpu",
            "split_sizes": sizes,
            "leakage_removed": leak,
        }
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        existing = [v for v in registry["versions"] if v["version"] != version]
        existing.append({"version": version, "path": version, "classifier": kind, "trained_at": now})
        registry["versions"] = existing

    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    log(f"Updated registry.json (active stays {registry['active']}).")


if __name__ == "__main__":
    main()
