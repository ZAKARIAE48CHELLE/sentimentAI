"""Shared, deterministic data splits for train/evaluate/error_analysis."""
import hashlib
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from avis_nlp.preprocess import normalize  # noqa: E402

ROOT = HERE.parent
DATA = ROOT.parent / "artifacts" / "data"
MODELS = ROOT / "models"
LABEL_MAP = {"positive": "positif", "negative": "negatif", "neutral": "neutre"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_splits():
    """train/val (10 %, stratified, seed 42) from train.csv; test = test.csv; leakage removed by normalized text."""
    full = pd.read_csv(DATA / "train.csv", keep_default_na=False)
    test = pd.read_csv(DATA / "test.csv", keep_default_na=False)
    for d in (full, test):
        d["label"] = d["label"].map(LABEL_MAP)
        d["norm"] = d["text"].map(normalize)
    full = full[(full["norm"] != "") & full["label"].notna()]
    test = test[(test["norm"] != "") & test["label"].notna()]
    train, val = train_test_split(full, test_size=0.10, stratify=full["label"], random_state=42)
    seen = set(train["norm"])
    counts = {"val_in_train": int(val["norm"].isin(seen).sum()), "test_in_train": int(test["norm"].isin(seen).sum())}
    val = val[~val["norm"].isin(seen)]
    test = test[~test["norm"].isin(seen)]
    counts["val_in_test"] = int(val["norm"].isin(set(test["norm"])).sum())
    val = val[~val["norm"].isin(set(test["norm"]))]
    sizes = {"train": len(train), "val": len(val), "test": len(test)}
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), counts, sizes
