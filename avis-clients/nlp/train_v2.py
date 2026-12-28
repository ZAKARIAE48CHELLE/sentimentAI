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
import time
from datetime import datetime, timezone
from typing import Any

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
AMAZON_EXTRA = MODELS.parent / "nlp" / "amazon_balanced.csv"  # balanced 3-class Amazon FR/EN (1-2 neg, 3 neu, 4-5 pos)
DARIJA_NEUTRAL_EXTRA = MODELS.parent / "nlp" / "darija_neutral_reviews.csv"  # optional: AfriSenti ary/arq neutral rows


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def augmentation(train, val=None, test=None):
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
    n_neu = 0
    blocked = set()
    if val is not None:
        blocked.update(val["text"].map(normalize_v2))
    if test is not None:
        blocked.update(test["text"].map(normalize_v2))
    if AMAZON_EXTRA.exists():
        amz = pd.read_csv(AMAZON_EXTRA, keep_default_na=False)
        amz = amz[amz["label"].isin(["positif", "neutre", "negatif"]) & (amz["text"].str.strip() != "")]
        if blocked:
            before = len(amz)
            amz = amz[~amz["text"].map(normalize_v2).isin(blocked)]
            log(f"{AMAZON_EXTRA.name}: {len(amz)} kept ({before - len(amz)} removed for val/test overlap)")
        n_neu += len(amz)
        parts.append(pd.DataFrame({"text": amz["text"], "label": amz["label"], "source": amz.get("source", "amazon_balanced"), "language": amz.get("language", "unknown")}))
    if DARIJA_NEUTRAL_EXTRA.exists():
        neu = pd.read_csv(DARIJA_NEUTRAL_EXTRA, keep_default_na=False)
        neu = neu[(neu["label"] == "neutre") & (neu["text"].str.strip() != "")]
        if blocked:
            before = len(neu)
            neu = neu[~neu["text"].map(normalize_v2).isin(blocked)]
            log(f"{DARIJA_NEUTRAL_EXTRA.name}: {len(neu)} kept ({before - len(neu)} removed for val/test overlap)")
        n_neu += len(neu)
        parts.append(pd.DataFrame({"text": neu["text"], "label": "neutre", "source": "darija_neutral_extra", "language": neu.get("language", "unknown")}))
    return pd.concat(parts, ignore_index=True), len(translit), len(seed), n_neu


def augmentation_weights(aug):
    """Balance NEG/POS/NEU total weight inside darija_seed_train, arabizi_translit, and user_feedback."""
    w = np.ones(len(aug), dtype=float)
    seed_mask = (aug["source"] == "darija_seed_train").to_numpy()
    if seed_mask.any():
        sc = aug.loc[seed_mask, "label"].value_counts()
        target = float(sc.mean())
        w[seed_mask] = aug.loc[seed_mask, "label"].map(lambda l: SEED_WEIGHT * (target / sc[l])).to_numpy()
        eff = aug.loc[seed_mask].assign(w=w[seed_mask]).groupby("label")["w"].sum().round(1).to_dict()
        log(f"seed counts={sc.to_dict()} | effective_weight={eff}")
    tr_mask = (aug["source"] == "arabizi_translit").to_numpy()
    if tr_mask.any():
        tc = aug.loc[tr_mask, "label"].value_counts()
        target = float(tc.mean())
        w[tr_mask] = aug.loc[tr_mask, "label"].map(lambda l: min(target / tc[l], 5.0)).to_numpy()
        eff = aug.loc[tr_mask].assign(w=w[tr_mask]).groupby("label")["w"].sum().round(1).to_dict()
        log(f"translit counts={tc.to_dict()} | effective_weight={eff}")
    fb_mask = (aug["source"] == "user_feedback").to_numpy()
    if fb_mask.any():
        fc = aug.loc[fb_mask, "label"].value_counts()
        fb_target = float(fc.mean())
        w[fb_mask] = aug.loc[fb_mask, "label"].map(lambda l: fb_target / fc[l]).to_numpy()
        eff = aug.loc[fb_mask].assign(w=w[fb_mask]).groupby("label")["w"].sum().round(1).to_dict()
        log(f"feedback counts={fc.to_dict()} | effective_weight={eff}")
    return w


def make_features():
    transformers: list[tuple[str, Any]] = [
        ("word", TfidfVectorizer(preprocessor=normalize_v2, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
                                 min_df=2, max_df=0.95, max_features=150_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize_v2, analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=2, max_df=0.95, max_features=250_000, sublinear_tf=True)),
    ]
    return FeatureUnion(transformers)


def make_clf(kind, C):
    if kind == "logreg":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=42)
    return CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced", random_state=42), cv=3)


GRID = {"logreg": [4, 8], "svm": [0.25, 0.5, 1]}
LABEL_ORDER = ["negatif", "neutre", "positif"]

if __name__ == "__main__":
    train, val, test, leak, sizes = load_splits()
    aug, n_tr, n_seed, n_neu = augmentation(train, val=val, test=test)
    weights = np.r_[np.ones(len(train)), augmentation_weights(aug)]
    full = pd.concat([train[["text", "label"]], aug[["text", "label"]]], ignore_index=True)
    log(f"splits {sizes}; +{n_tr} transliterated, +{n_seed} lexicon rows, +{n_neu} amazon_balanced/extra rows -> train {len(full)}")
    feats = make_features()
    Xtr = feats.fit_transform(full["text"])
    Xva = feats.transform(val["text"])
    log(f"features fitted: {Xtr.shape}")
    y_tr = np.asarray(full["label"])
    sub = np.random.RandomState(42).choice(Xtr.shape[0], size=min(100_000, Xtr.shape[0]), replace=False)
    tuning, best = {}, {}
    for kind, grid in GRID.items():
        tuning[kind] = {}
        for C in grid:
            clf = make_clf(kind, C).fit(Xtr[sub], y_tr[sub], sample_weight=weights[sub])
            f1 = f1_score(val["label"], clf.predict(Xva), average="macro")
            tuning[kind][str(C)] = round(float(f1), 4)
            log(f"tune {kind} C={C} val macroF1={f1:.4f}")
        best[kind] = float(max(grid, key=lambda c: tuning[kind][str(c)]))
    finals = {}
    for kind, C in best.items():
        clf = make_clf(kind, C).fit(Xtr, y_tr, sample_weight=weights)
        f1 = f1_score(val["label"], clf.predict(Xva), average="macro")
        finals[kind] = {"C": C, "val_macro_f1": round(float(f1), 4)}
        joblib.dump(Pipeline([("features", feats), ("clf", clf)]), MODELS / f"_candidate_v2_{kind}.joblib", compress=3)
        log(f"refit {kind} C={C} on full train: val macroF1={f1:.4f}")
    winner = max(finals, key=lambda k: finals[k]["val_macro_f1"])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    registry = json.loads((MODELS / "registry.json").read_text(encoding="utf-8"))
    for kind, version in ((winner, "sentiment-v2"), ("logreg" if winner == "svm" else "svm", "sentiment-logreg-v2")):
        out = MODELS / version
        out.mkdir(parents=True, exist_ok=True)
        (MODELS / f"_candidate_v2_{kind}.joblib").replace(out / "pipeline.joblib")
        cfg = {"model_version": version, "labels": LABEL_ORDER, "trained_at": now, "sklearn_version": sklearn.__version__,
               "classifier": kind, "preprocess": "normalize_v2",
               "hyperparameters": {"C": best[kind], "class_weight": "balanced", "seed_weight": SEED_WEIGHT,
                                   "class_balanced_augmentation": True,
                                   "word_tfidf": "1-2 grams, min_df 2, max_df 0.95, max_features 150000, sublinear",
                                   "char_tfidf": "char_wb 2-5, min_df 2, max_df 0.95, max_features 250000, sublinear",
                                   "calibration": "sigmoid cv=3" if kind == "svm" else None},
               "selection": {"metric": "val macro F1", "tuning_on": f"{len(sub)} train rows", "grid": tuning, "final": finals},
               "augmentation": {"arabizi_transliterated_rows": n_tr, "lexicon_rows": n_seed, "amazon_balanced_rows": n_neu, "lexicon_heldout_entries": sum(darija_seed.held_out(e) for _, e in darija_seed._entries()),
                                "note": "lexicon written by the assistant, to be reviewed by a native speaker; val/test never augmented"},
               "data": {"train.csv": sha256(DATA / "train.csv"), "test.csv": sha256(DATA / "test.csv")},
               "split_sizes": sizes, "leakage_removed": leak}
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        registry["versions"] = [v for v in registry["versions"] if v["version"] != version] + [
            {"version": version, "path": version, "classifier": kind, "trained_at": now}]
    (MODELS / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    log(f"saved sentiment-v2 ({winner}) and sentiment-logreg-v2")
