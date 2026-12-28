"""Create deterministic, leak-free train/test splits for neutral FR/EN and Darija datasets.

Outputs:
    avis-clients/nlp/fair_train/amazon_balanced_train.csv
    avis-clients/nlp/fair_train/darija_neutral_train.csv
    avis-clients/nlp/fair_test/amazon_balanced_test.csv
    avis-clients/nlp/fair_test/darija_neutral_test.csv
    avis-clients/nlp/fair_test/neutral_fr_test.csv
    avis-clients/nlp/fair_test/split_summary.json

Guarantees:
    - Deduplicated by normalize_v2(text) within each dataset
    - Zero normalized-text overlap between fair_train/ and fair_test/
    - Zero normalized-text overlap between fair_test/ and existing train/val/test splits
"""
import json
from pathlib import Path

import pandas as pd

from avis_nlp.preprocess import normalize_v2
from common import load_splits

NLP_DIR = Path(__file__).resolve().parent
TRAIN_OUT = NLP_DIR / "fair_train"
TEST_OUT = NLP_DIR / "fair_test"
SEED = 42


def dedup_and_filter(df: pd.DataFrame, blocked: set[str]) -> tuple[pd.DataFrame, int, int]:
    df = df[df["text"].astype(str).str.strip() != ""].copy()
    df["_key"] = df["text"].astype(str).map(normalize_v2)
    before = len(df)
    df = df[df["_key"] != ""].drop_duplicates(subset=["_key"], keep="first")
    n_dedup = before - len(df)
    in_blocked = df["_key"].isin(blocked)
    n_blocked = int(in_blocked.sum())
    df = df[~in_blocked].copy()
    return df, n_dedup, n_blocked


def main() -> None:
    TRAIN_OUT.mkdir(parents=True, exist_ok=True)
    TEST_OUT.mkdir(parents=True, exist_ok=True)

    train_base, val_base, test_base, _, _ = load_splits()
    base_keys: set[str] = set()
    for part in (train_base, val_base, test_base):
        base_keys.update(part["text"].astype(str).map(normalize_v2))
    base_keys.discard("")

    summary: dict = {"seed": SEED, "base_blocked_keys": len(base_keys)}

    # 1. Amazon balanced (FR + EN, neg/neu/pos) -> stratified 1,000 per (language, label) for test
    amz = pd.read_csv(NLP_DIR / "amazon_balanced.csv", keep_default_na=False)
    amz = amz[amz["label"].isin(["negatif", "neutre", "positif"])]
    amz, amz_dedup, amz_blocked = dedup_and_filter(amz, base_keys)

    amz_test_parts = []
    for (_, _), group in amz.groupby(["language", "label"], sort=True):
        amz_test_parts.append(group.sample(n=min(1000, len(group)), random_state=SEED))
    amz_test = pd.concat(amz_test_parts, ignore_index=True)
    amz_test_keys = set(amz_test["_key"])
    amz_train = amz[~amz["_key"].isin(amz_test_keys)].copy()

    amz_train.drop(columns=["_key"]).to_csv(TRAIN_OUT / "amazon_balanced_train.csv", index=False)
    amz_test.drop(columns=["_key"]).to_csv(TEST_OUT / "amazon_balanced_test.csv", index=False)
    summary["amazon_balanced"] = {
        "dedup_removed": amz_dedup,
        "base_overlap_removed": amz_blocked,
        "train_rows": len(amz_train),
        "test_rows": len(amz_test),
        "test_by_label": amz_test["label"].value_counts().to_dict(),
        "test_by_lang": amz_test["language"].value_counts().to_dict(),
    }

    # 2. Darija neutral -> stratified 20% test by language
    dar = pd.read_csv(NLP_DIR / "darija_neutral_reviews.csv", keep_default_na=False)
    dar = dar[dar["label"] == "neutre"]
    dar, dar_dedup, dar_blocked = dedup_and_filter(dar, base_keys)

    dar_test_parts = []
    for _, group in dar.groupby("language", sort=True):
        n_test = max(1, round(len(group) * 0.20))
        dar_test_parts.append(group.sample(n=n_test, random_state=SEED))
    dar_test = pd.concat(dar_test_parts, ignore_index=True)
    dar_test_keys = set(dar_test["_key"])
    dar_train = dar[~dar["_key"].isin(dar_test_keys)].copy()

    dar_train.drop(columns=["_key"]).to_csv(TRAIN_OUT / "darija_neutral_train.csv", index=False)
    dar_test.drop(columns=["_key"]).to_csv(TEST_OUT / "darija_neutral_test.csv", index=False)
    summary["darija_neutral"] = {
        "dedup_removed": dar_dedup,
        "base_overlap_removed": dar_blocked,
        "train_rows": len(dar_train),
        "test_rows": len(dar_test),
        "test_by_lang": dar_test["language"].value_counts().to_dict(),
    }

    # 3. French neutral-only extra test (2,000 unseen rows not in base or fair_train)
    neu = pd.read_csv(NLP_DIR / "neutral_reviews.csv", keep_default_na=False)
    neu = neu[(neu["label"] == "neutre") & (neu["language"] == "french")]
    blocked_neu = base_keys | set(amz_train["_key"]) | amz_test_keys
    neu, neu_dedup, neu_blocked = dedup_and_filter(neu, blocked_neu)
    neu_test = neu.sample(n=min(2000, len(neu)), random_state=SEED)
    neu_test.drop(columns=["_key"]).to_csv(TEST_OUT / "neutral_fr_test.csv", index=False)
    summary["neutral_fr_test"] = {
        "dedup_removed": neu_dedup,
        "overlap_removed": neu_blocked,
        "available_clean_rows": len(neu),
        "test_rows": len(neu_test),
    }

    # Sanity checks: zero overlap between train and test
    assert not (set(amz_train["_key"]) & amz_test_keys), "Leakage in amazon_balanced!"
    assert not (set(dar_train["_key"]) & dar_test_keys), "Leakage in darija_neutral!"
    assert not (set(neu_test["_key"]) & set(amz_train["_key"])), "Leakage in neutral_fr_test!"

    (TEST_OUT / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
