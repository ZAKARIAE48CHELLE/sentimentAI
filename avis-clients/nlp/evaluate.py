"""Evaluate LogReg, SVM, XLM-R (+ old baseline) on the same cleaned test split."""
import json
import statistics
import sys
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from common import MODELS, ROOT, load_splits

LABELS = ["negatif", "neutre", "positif"]
XLMR = ROOT.parent / "artifacts" / "models" / "xlmr"


def timing(predict_one, predict_batch, texts):
    single = []
    for t in texts[:100]:
        s = time.perf_counter(); predict_one(t); single.append((time.perf_counter() - s) * 1000)
    s = time.perf_counter(); predict_batch(texts[:1000]); batch = (time.perf_counter() - s) * 1000
    return {"single_median_ms": round(statistics.median(single), 3), "batch_1000_ms": round(batch, 1)}


def metrics(y, pred, lang):
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    per_lang = {}
    for lg in sorted(set(lang)):
        m = lang == lg
        if m.sum() >= 20:
            per_lang[lg] = {"n": int(m.sum()), "macro_f1": round(float(f1_score(y[m], pred[m], labels=sorted(set(y[m])), average="macro", zero_division=0)), 4)}
    return {"n_test": int(len(y)), "accuracy": round(float(accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)), 4),
            "per_class": {l: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4), "f1": round(float(f[i]), 4), "support": int(n[i])} for i, l in enumerate(LABELS)},
            "per_language_macro_f1": per_lang}, confusion_matrix(y, pred, labels=LABELS).tolist()


def sk_model(pipe, map_old=False):
    fix = (lambda a: np.array([{"positive": "positif", "negative": "negatif", "neutral": "neutre"}[x] for x in a])) if map_old else np.asarray
    return lambda xs: fix(pipe.predict(xs)), lambda t: pipe.predict_proba([t])


def xlmr_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(XLMR)
    model = AutoModelForSequenceClassification.from_pretrained(XLMR, torch_dtype=torch.float16).cuda().eval()
    id2 = {int(k): {"positive": "positif", "negative": "negatif", "neutral": "neutre"}[v] for k, v in model.config.id2label.items()}

    @torch.inference_mode()
    def predict(xs, bs=128):
        order = np.argsort([len(x) for x in xs]); out = np.empty(len(xs), dtype=object)
        for i in range(0, len(xs), bs):
            idx = order[i:i + bs]
            enc = tok([xs[j] for j in idx], truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda")
            out[idx] = [id2[k] for k in model(**enc).logits.argmax(-1).tolist()]
        torch.cuda.synchronize()
        return out
    return predict, lambda t: predict([t])


if __name__ == "__main__":
    _, _, test, leak, sizes = load_splits()
    X, y, lang = test["text"].tolist(), test["label"].values, test["language"].values
    cfg = json.loads((MODELS / "sentiment-v1" / "config.json").read_text(encoding="utf-8"))
    served = cfg["classifier"]
    other = "svm" if served == "logreg" else "logreg"
    models = {served: sk_model(joblib.load(MODELS / "sentiment-v1" / "pipeline.joblib")),
              other: sk_model(joblib.load(MODELS / f"_candidate_{other}.joblib"))}
    try:
        models["xlmr"] = xlmr_model()
    except Exception as e:
        print("xlmr skipped:", e)
    sys.path.insert(0, str(ROOT.parent / "Model"))
    try:
        models["old_model_final (baseline, possibly inflated)"] = sk_model(joblib.load(ROOT.parent / "Model" / "Model final.joblib"), map_old=True)
    except Exception as e:
        print("baseline skipped:", e)
    comparison = {}
    for name, (pb, p1) in models.items():
        t = time.time(); pred = pb(X); print(f"{name}: predicted test in {time.time() - t:.0f}s", flush=True)
        m, cm = metrics(y, np.asarray(pred), lang)
        m["inference"] = timing(p1, pb, X)
        m["device"] = "cuda fp16" if name == "xlmr" else "cpu"
        comparison[name] = m
        print(name, m["accuracy"], m["macro_f1"], m["inference"], flush=True)
        if name == served:
            (MODELS / "sentiment-v1" / "metrics.json").write_text(json.dumps({"model_version": "sentiment-v1", "classifier": served, **m, "leakage_removed": leak, "split_sizes": sizes}, indent=2), encoding="utf-8")
            (MODELS / "sentiment-v1" / "confusion_matrix.json").write_text(json.dumps({"labels": LABELS, "rows_true_cols_pred": cm}, indent=2), encoding="utf-8")
        comparison[name]["confusion_matrix"] = cm
    (MODELS / "comparison.json").write_text(json.dumps({"served": served, "test_split": sizes["test"], "models": comparison}, indent=2), encoding="utf-8")
