"""Compare model versions on the same sets (usage: python evaluate_v2.py sentiment-v1 sentiment-v2 [--xlmr-sample N]).

Sets
  general      the shared test split (EN / FR / Arabic-script Darija / MSA), every row (sklearn) or a stratified sample (slow models)
  arabizi_test Darija rows of the TEST split transliterated to Latin script (a different random seed from training)
  unseen_vocab hand-written lexicon entries that never reached training (darija_seed.held_out)
  panel        34 free-form customer-style phrases, labelled by hand (some words were trained on, some not)
Writes docs/darija_eval.json and prints a table."""
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore")
from arabizi import is_arabic, to_arabizi  # noqa: E402
from avis_nlp.predictor import SentimentPredictor  # noqa: E402
from common import MODELS, load_splits  # noqa: E402
import darija_seed  # noqa: E402

LABELS = ["negatif", "neutre", "positif"]


def predict(model, texts, chunk=4000):
    out = []
    for i in range(0, len(texts), chunk):
        out += [r["label"] for r in model.predict(list(texts[i:i + chunk]))]
    return out


def metrics(y, p):
    rec = recall_score(y, p, labels=LABELS, average=None, zero_division=0)
    return {"n": len(y), "macro_f1": round(f1_score(y, p, labels=LABELS, average="macro", zero_division=0), 4),
            "accuracy": round(accuracy_score(y, p), 4), "recall": {l: round(float(r), 3) for l, r in zip(LABELS, rec)}}


def main(versions, xlmr_sample):
    _, _, test, _, _ = load_splits()
    rng = random.Random(99)
    dar = test[test["language"].isin(["darija", "darija_or_msa"]) & test["text"].map(is_arabic)]
    dar = dar.sample(min(4000, len(dar)), random_state=99)
    sets = {"arabizi_test": pd.DataFrame({"text": [to_arabizi(t, rng) for t in dar["text"]], "label": dar["label"].values}),
            "unseen_vocab": pd.DataFrame(darija_seed.make_rows("heldout"))[["text", "label"]],
            "panel": pd.DataFrame(darija_seed.PANEL, columns=["text", "label"])}
    results, panel_preds = {}, {}
    for v in versions:
        slow = "xlmr" in v
        m = SentimentPredictor(MODELS, v)
        res = {}
        gen = test.groupby("label").sample(n=xlmr_sample // 3, random_state=5) if slow else test
        p = predict(m, gen["text"].tolist())
        res["general" + (f"_sample{len(gen)}" if slow else "")] = metrics(gen["label"].tolist(), p)
        g = gen.assign(pred=p)
        res["by_language"] = {lang: metrics(d["label"].tolist(), d["pred"].tolist()) for lang, d in g.groupby("language") if len(d) >= 30}
        for name, d in sets.items():
            pp = predict(m, d["text"].tolist())
            res[name] = metrics(d["label"].tolist(), pp)
            if name == "panel":
                panel_preds[v] = pp
        results[v] = res
        print(v, {k: (r["macro_f1"], r["accuracy"]) for k, r in res.items() if k != "by_language"}, flush=True)
    panel = sets["panel"]
    results["_panel_detail"] = [{"text": t, "expected": e, **{v: panel_preds[v][i] for v in versions}} for i, (t, e) in enumerate(zip(panel["text"], panel["label"]))]
    out = Path(__file__).resolve().parents[1] / "docs" / "darija_eval.json"
    out.parent.mkdir(exist_ok=True)
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    prev = {d["text"]: d for d in old.get("_panel_detail", [])}
    for d in results["_panel_detail"]:
        prev.setdefault(d["text"], {}).update(d)
    results["_panel_detail"] = list(prev.values())
    old.update(results)
    out.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[1:]
    n = 3000
    if "--xlmr-sample" in args:
        i = args.index("--xlmr-sample")
        n = int(args[i + 1])
        del args[i:i + 2]
    main(args, n)
