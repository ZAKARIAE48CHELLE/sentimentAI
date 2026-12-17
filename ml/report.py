"""Shared scoring so every model is judged the same way on the same test set."""
import json
from pathlib import Path

import mlflow
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "artifacts" / "metrics"
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
mlflow.set_experiment("sentiment-comparison")


def score(test, pred, seconds):
    out = {"accuracy": round(accuracy_score(test["label"], pred), 4),
           "macro_f1": round(f1_score(test["label"], pred, average="macro"), 4),
           "train_seconds": round(seconds, 1), "by_language": {}}
    for lang, part in test.assign(pred=pred).groupby("language"):
        out["by_language"][lang] = {
            "rows": len(part),
            "accuracy": round(accuracy_score(part["label"], part["pred"]), 4),
            "macro_f1": round(f1_score(part["label"], part["pred"], average="macro"), 4)}
    return out


def log(name, m):
    """Write artifacts/metrics/<name>.json (DVC metric) and the same numbers to the active MLflow run."""
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / f"{name}.json").write_text(json.dumps(m, indent=2))
    mlflow.log_metrics({"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                        "train_seconds": m["train_seconds"]})
    for lang, g in m["by_language"].items():
        mlflow.log_metrics({f"{lang}_accuracy": g["accuracy"], f"{lang}_macro_f1": g["macro_f1"]})
    print(f"{name}: accuracy {m['accuracy']} | macro F1 {m['macro_f1']}")
