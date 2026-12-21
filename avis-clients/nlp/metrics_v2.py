"""Write metrics.json + confusion_matrix.json for sentiment-v2 / sentiment-logreg-v2 on the untouched test split (same format as v1)."""
import json, sys, time, warnings
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
warnings.filterwarnings("ignore")
from avis_nlp.predictor import SentimentPredictor
from common import MODELS, load_splits

L = ["negatif", "neutre", "positif"]
_, _, test, leak, sizes = load_splits()
for v in sys.argv[1:]:
    m = SentimentPredictor(MODELS, v)
    t0 = time.perf_counter()
    p = [r["label"] for i in range(0, len(test), 4000) for r in m.predict(test["text"].iloc[i:i + 4000].tolist())]
    ms = (time.perf_counter() - t0) * 1000 / len(test)
    y = test["label"].tolist()
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=L, zero_division=0)
    g = test.assign(pred=p)
    out = {"model_version": v, "classifier": json.loads((MODELS / v / "config.json").read_text())["classifier"], "n_test": len(test),
           "accuracy": round(accuracy_score(y, p), 4), "macro_f1": round(f1_score(y, p, labels=L, average="macro"), 4),
           "per_class": {l: {"precision": round(float(a), 4), "recall": round(float(b), 4), "f1": round(float(c), 4), "support": int(d)} for l, a, b, c, d in zip(L, pr, rc, f1, sup)},
           "per_language_macro_f1": {k: {"n": len(d), "macro_f1": round(f1_score(d["label"], d["pred"], labels=L, average="macro", zero_division=0), 4)} for k, d in g.groupby("language") if len(d) >= 30},
           "inference": {"ms_per_review_batch": round(ms, 3)}, "device": "cpu", "leakage_removed": leak, "split_sizes": sizes}
    (MODELS / v / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    cm = confusion_matrix(y, p, labels=L)
    (MODELS / v / "confusion_matrix.json").write_text(json.dumps({"labels": L, "rows_true_cols_pred": cm.tolist()}, indent=2), encoding="utf-8")
    print(v, out["macro_f1"], out["accuracy"])
