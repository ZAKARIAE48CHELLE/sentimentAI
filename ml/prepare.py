"""Merge the Kaggle EN/FR datasets with the existing Darija/Arabic dataset into one train/test split."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "data" / "kaggle"
OUT = ROOT / "artifacts" / "data"
P = yaml.safe_load(open(ROOT / "params.yaml"))
SEED, PP = P["seed"], P["prepare"]
LABELS = {"negative", "neutral", "positive"}


def sample(df, n):
    return df if n is None or n >= len(df) else df.sample(n, random_state=SEED)


def frame(text, label, source, language):
    return pd.DataFrame({"text": text.astype(str).values, "label": label.values,
                         "source": source, "language": language})


def kaggle():
    # french_tweets is a machine translation of sentiment140 (same row order, ~74k rows dropped).
    # Take EN and FR from alternating 200k-row blocks, leaving a 80k gap, so a tweet never
    # appears in both languages (it could otherwise sit in train in EN and in test in FR).
    e = pd.read_csv(K / "sentiment140/training.1600000.processed.noemoticon.csv",
                    header=None, encoding="latin-1", usecols=[0, 5])
    e = e[(np.arange(len(e)) // 200_000) % 2 == 0]
    f = pd.read_csv(K / "french_tweets/french_tweets.csv")
    pos = np.arange(len(f))
    f = f[((pos // 200_000) % 2 == 1) & (pos % 200_000 < 120_000)]
    e, f = sample(e, PP["sentiment140"]), sample(f, PP["french_tweets"])

    a = pd.concat([pd.read_csv(K / f"allocine/{s}.csv") for s in ("train", "valid", "test")])
    a = sample(a.dropna(subset=["review"]), PP["allocine"])

    tr = pd.concat([pd.read_csv(K / "twitter_reddit/Twitter_Data.csv").rename(columns={"clean_text": "t"}),
                    pd.read_csv(K / "twitter_reddit/Reddit_Data.csv").rename(columns={"clean_comment": "t"})])
    tr = sample(tr.dropna(subset=["t", "category"]), PP["twitter_reddit"])

    air = sample(pd.read_csv(K / "airline/Tweets.csv"), PP["airline"])

    pol = {-1: "negative", 0: "neutral", 1: "positive"}
    return pd.concat([
        frame(e[5], e[0].map({0: "negative", 4: "positive"}), "sentiment140", "english"),
        frame(f["text"], f["label"].map({0: "negative", 1: "positive"}), "french_tweets", "french"),
        frame(a["review"], a["polarity"].map({0: "negative", 1: "positive"}), "allocine", "french"),
        frame(tr["t"], tr["category"].astype(int).map(pol), "twitter_reddit", "english"),
        frame(air["text"], air["airline_sentiment"], "airline", "english"),
    ], ignore_index=True)


def main():
    k = kaggle()
    k = k[k["text"].str.strip() != ""].drop_duplicates("text")
    ktr, kte = train_test_split(k, test_size=PP["test_size"], stratify=k["label"], random_state=SEED)

    # Existing dataset keeps its own split so its test rows stay comparable with the old notebook.
    d = pd.read_csv(ROOT / "Model/sentiment_dataset.csv")
    d["text"] = d["text"].fillna("").astype(str)
    d = d[d["label"].isin(LABELS)]
    if PP["drop_weak"]:
        d = d[d["quality"] != "weak"]
    cols = ["text", "label", "source", "language"]
    train = pd.concat([ktr, d[d["split"] == "train"][cols]], ignore_index=True)
    test = pd.concat([kte, d[d["split"] == "test"][cols]], ignore_index=True)
    # A text in both splits would inflate scores: keep it in test only.
    train = train[~train["text"].isin(set(test["text"]))]

    assert set(train["label"]) <= LABELS and set(test["label"]) <= LABELS
    OUT.mkdir(parents=True, exist_ok=True)
    train.sample(frac=1, random_state=SEED).to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    print("train", len(train), "| test", len(test))
    print(pd.crosstab(test["language"], test["label"], margins=True))


if __name__ == "__main__":
    main()
