"""sentiment-v2: same recipe as train.py (TF-IDF word+char, calibrated LinearSVC / LogReg, class_weight balanced,
same splits) plus
  1. normalize_v2 (canonical spelling of arabizi tokens),
  2. Latin-script Darija: the labelled Arabic-script Darija rows of the TRAIN split transliterated to arabizi
     (val and test are never augmented), and
  3. the hand-written lexicon of darija_seed.py (entries held out for evaluation are excluded).
Saves models/sentiment-v2 (best of svm/logreg) and models/sentiment-logreg-v2; registry.json gets both entries
appended (the active version is NOT changed here: promote after evaluate_v2.py)."""
import json
import random
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from arabizi import is_arabic, to_arabizi
from common import DATA, MODELS, load_splits, sha256
from avis_nlp.preprocess import normalize_v2
import darija_seed

T0 = time.time()
SEED_WEIGHT = 3.0
FEEDBACK = MODELS.parent / "feedback_export.csv"  # optional: rows corrected by users (text,label), see /sentiment/feedback


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def augmentation(train):
    rng = random.Random(7)
    dar = train[train["language"].isin(["darija", "darija_or_msa"]) & train["text"].map(is_arabic)]
    translit = pd.DataFrame({"text": [to_arabizi(t, rng) for t in dar["text"]], "label": dar["label"].values,
                             "source": "arabizi_translit", "language": "maghrebi_arabizi"})
    seed = pd.DataFrame([r for s in range(3) for r in darija_seed.make_rows("train", seed=s)])
    parts = [translit, seed]
    if FEEDBACK.exists():
        fb = pd.read_csv(FEEDBACK, keep_default_na=False)
        fb = fb[fb["label"].isin(["positif", "neutre", "negatif"]) & (fb["text"].str.strip() != "")]
        parts.append(pd.DataFrame({"text": fb["text"], "label": fb["label"], "source": "user_feedback", "language": "feedback"}))
        log(f"user feedback rows: {len(fb)}")
    return pd.concat(parts, ignore_index=True), len(translit), len(seed)


def make_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize_v2, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
                                 min_df=2, max_df=0.95, max_features=150_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize_v2, analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=2, max_df=0.95, max_features=250_000, sublinear_tf=True)),
    ])


def make_clf(kind, C):
    if kind == "logreg":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=42)
    return CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced", random_state=42), cv=3)


GRID = {"logreg": [4, 8], "svm": [0.25, 0.5, 1]}
LABEL_ORDER = ["negatif", "neutre", "positif"]

if __name__ == "__main__":
    train, val, test, leak, sizes = load_splits()
    aug, n_tr, n_seed = augmentation(train)
    weights = np.r_[np.ones(len(train)), np.where(aug["source"] == "darija_seed_train", SEED_WEIGHT, 1.0)]
    full = pd.concat([train[["text", "label"]], aug[["text", "label"]]], ignore_index=True)
    log(f"splits {sizes}; +{n_tr} transliterated, +{n_seed} lexicon rows -> train {len(full)}")
    feats = make_features()
    Xtr = feats.fit_transform(full["text"])
    Xva = feats.transform(val["text"])
    log(f"features fitted: {Xtr.shape}")
    sub = np.random.RandomState(42).choice(Xtr.shape[0], size=min(100_000, Xtr.shape[0]), replace=False)
    tuning, best = {}, {}
    for kind, grid in GRID.items():
        tuning[kind] = {}
        for C in grid:
            clf = make_clf(kind, C).fit(Xtr[sub], full["label"].values[sub], sample_weight=weights[sub])
            f1 = f1_score(val["label"], clf.predict(Xva), average="macro")
            tuning[kind][str(C)] = round(float(f1), 4)
            log(f"tune {kind} C={C} val macroF1={f1:.4f}")
        best[kind] = float(max(grid, key=lambda c: tuning[kind][str(c)]))
    finals = {}
    for kind, C in best.items():
        clf = make_clf(kind, C).fit(Xtr, full["label"], sample_weight=weights)
        f1 = f1_score(val["label"], clf.predict(Xva), average="macro")
        finals[kind] = {"C": C, "val_macro_f1": round(float(f1), 4)}
        joblib.dump(Pipeline([("features", feats), ("clf", clf)]), MODELS / f"_candidate_v2_{kind}.joblib", compress=3)
        log(f"refit {kind} C={C} on full train: val macroF1={f1:.4f}")
    winner = max(finals, key=lambda k: finals[k]["val_macro_f1"])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    registry = json.loads((MODELS / "registry.json").read_text(encoding="utf-8"))
    for kind, version in (("svm" if winner == "svm" else winner, "sentiment-v2"), ("logreg" if winner == "svm" else "svm", "sentiment-logreg-v2")):
        out = MODELS / version
        out.mkdir(parents=True, exist_ok=True)
        (MODELS / f"_candidate_v2_{kind}.joblib").replace(out / "pipeline.joblib")
        cfg = {"model_version": version, "labels": LABEL_ORDER, "trained_at": now, "sklearn_version": sklearn.__version__,
               "classifier": kind, "preprocess": "normalize_v2",
               "hyperparameters": {"C": best[kind], "class_weight": "balanced", "seed_weight": SEED_WEIGHT,
                                   "word_tfidf": "1-2 grams, min_df 2, max_df 0.95, max_features 150000, sublinear",
                                   "char_tfidf": "char_wb 2-5, min_df 2, max_df 0.95, max_features 250000, sublinear",
                                   "calibration": "sigmoid cv=3" if kind == "svm" else None},
               "selection": {"metric": "val macro F1", "tuning_on": f"{len(sub)} train rows", "grid": tuning, "final": finals},
               "augmentation": {"arabizi_transliterated_rows": n_tr, "lexicon_rows": n_seed, "lexicon_heldout_entries": sum(darija_seed.held_out(e) for _, e in darija_seed._entries()),
                                "note": "lexicon written by the assistant, to be reviewed by a native speaker; val/test never augmented"},
               "data": {"train.csv": sha256(DATA / "train.csv"), "test.csv": sha256(DATA / "test.csv")},
               "split_sizes": sizes, "leakage_removed": leak}
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        registry["versions"] = [v for v in registry["versions"] if v["version"] != version] + [
            {"version": version, "path": version, "classifier": kind, "trained_at": now}]
    (MODELS / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    log(f"saved sentiment-v2 ({winner}) and sentiment-logreg-v2")
