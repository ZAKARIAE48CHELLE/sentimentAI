"""Train LogReg vs calibrated LinearSVC on TF-IDF(word+char), tune C on val, save best as models/sentiment-v1."""
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from common import DATA, MODELS, load_splits, normalize, sha256

VERSION = "sentiment-v1"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def make_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
                                 min_df=2, max_df=0.95, max_features=150_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=2, max_df=0.95, max_features=200_000, sublinear_tf=True)),
    ])


def make_clf(kind, C):
    if kind == "logreg":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=42)
    return CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced", random_state=42), cv=3)


GRID = {"logreg": [0.5, 1, 2, 4, 8], "svm": [0.05, 0.1, 0.25, 0.5, 1]}

if __name__ == "__main__":
    train, val, test, leak, sizes = load_splits()
    log(f"splits {sizes} leakage removed {leak}")
    feats = make_features()
    # Fitted on the train split only; the same fitted object goes into each saved Pipeline.
    Xtr = feats.fit_transform(train["text"])
    Xva = feats.transform(val["text"])
    log(f"features fitted: {Xtr.shape}")
    rng = np.random.RandomState(42)
    sub = rng.choice(Xtr.shape[0], size=min(100_000, Xtr.shape[0]), replace=False)  # shortcut: C tuned on 100k subsample of train, use full train if time allows
    tuning, best = {}, {}
    for kind, grid in GRID.items():
        tuning[kind] = {}
        for C in grid:
            clf = make_clf(kind, C).fit(Xtr[sub], train["label"].values[sub])
            f1 = f1_score(val["label"], clf.predict(Xva), average="macro")
            tuning[kind][str(C)] = round(float(f1), 4)
            log(f"tune {kind} C={C} val macroF1={f1:.4f}")
        best[kind] = float(max(grid, key=lambda c: tuning[kind][str(c)]))
    finals = {}
    for kind, C in best.items():
        clf = make_clf(kind, C).fit(Xtr, train["label"])
        f1 = f1_score(val["label"], clf.predict(Xva), average="macro")
        finals[kind] = {"C": C, "val_macro_f1": round(float(f1), 4)}
        pipe = Pipeline([("features", feats), ("clf", clf)])
        joblib.dump(pipe, MODELS / f"_candidate_{kind}.joblib", compress=3)
        log(f"refit {kind} C={C} on full train: val macroF1={f1:.4f}")
    winner = max(finals, key=lambda k: finals[k]["val_macro_f1"])
    out = MODELS / VERSION
    out.mkdir(parents=True, exist_ok=True)
    (MODELS / f"_candidate_{winner}.joblib").replace(out / "pipeline.joblib")
    config = {
        "model_version": VERSION, "labels": ["negatif", "neutre", "positif"],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "classifier": winner,
        "hyperparameters": {"C": best[winner], "class_weight": "balanced",
                            "word_tfidf": "1-2 grams, min_df 2, max_df 0.95, max_features 150000, sublinear",
                            "char_tfidf": "char_wb 2-5, min_df 2, max_df 0.95, max_features 200000, sublinear",
                            "calibration": "sigmoid cv=3" if winner == "svm" else None},
        "selection": {"metric": "val macro F1", "tuning_on": f"{len(sub)} train rows", "grid": tuning, "final": finals},
        "data": {"train.csv": sha256(DATA / "train.csv"), "test.csv": sha256(DATA / "test.csv")},
        "split_sizes": sizes, "leakage_removed": leak,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (MODELS / "registry.json").write_text(json.dumps({"active": VERSION, "versions": [
        {"version": VERSION, "path": VERSION, "classifier": winner, "trained_at": config["trained_at"]}]}, indent=2), encoding="utf-8")
    log(f"saved {winner} as {VERSION}")
