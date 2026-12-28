"""Log the avis-clients models to MLflow with data versioning (no retraining).

For each served model (sentiment-v1 SVM, sentiment-logreg-v1, sentiment-xlmr-v1) one run in experiment
"avis-clients" with:
- dataset inputs (MLflow Datasets): the exact train / validation / test splits, each with a content digest,
  source file, row count and label profile (context = training / validation / test);
- tags with the DVC md5 of every upstream data version (raw Kaggle folder, Darija dataset, merged CSVs)
  and the sha256 of the CSVs recorded in the model's config.json;
- params (hyperparameters, split sizes, leakage counts), metrics (test accuracy, macro F1, per class,
  per language, inference times) and artifacts (config, metrics, confusion matrix, EVALUATION.md);
- the sklearn pipelines are also logged as MLflow models and registered in the Model Registry
  ("avis-sentiment-svm", "avis-sentiment-logreg"). XLM-R weights (1.1 GB) stay versioned by DVC/models/;
  its run records their path and sha256 instead of copying them.

It also back-fills dataset inputs onto the runs of the earlier "sentiment-comparison" experiment
(ml/ pipeline), which used the same train.csv / test.csv (checked against dvc.lock).

Run from anywhere:  python avis-clients/nlp/log_mlflow.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
import yaml

NLP = Path(__file__).resolve().parent
APP = NLP.parent                      # avis-clients/
ROOT = APP.parent                     # sentimentAI/ (DVC repo, mlflow.db)
MODELS = APP / "models"
sys.path.insert(0, str(NLP))
from common import load_splits  # noqa: E402  (same split code as train.py)

# MLFLOW_TRACKING_URI (e.g. http://mlflow:5000 for the compose service) wins; default: local sqlite file
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
LABEL_FR = {"negative": "negatif", "neutral": "neutre", "positive": "positif"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dvc_versions():
    """md5 of every data dependency/output DVC recorded (dvc.lock + *.dvc files)."""
    out = {}
    lock = yaml.safe_load(open(ROOT / "dvc.lock"))
    for stage in lock["stages"].values():
        for item in stage.get("deps", []) + stage.get("outs", []):
            p = item["path"]
            if p.startswith(("data", "Model/", "artifacts/data")):
                out[p] = item["md5"]
    for f in [ROOT / "data/kaggle.dvc", ROOT / "Model/sentiment_dataset.csv.dvc"]:
        o = yaml.safe_load(open(f))["outs"][0]
        out[str(f.relative_to(ROOT)).replace("\\", "/").removesuffix(".dvc")] = o["md5"]
    return out


def dataset(df, name, source):
    d = df[["text", "label"]].copy()
    d["label"] = d["label"].map(lambda x: LABEL_FR.get(x, x))
    return mlflow.data.from_pandas(d, source=str(source), targets="label", name=name)


def flat_metrics(m):
    out = {}
    if "accuracy" in m and m["accuracy"] is not None:
        out["test_accuracy"] = m["accuracy"]
    if "macro_f1" in m and m["macro_f1"] is not None:
        out["test_macro_f1"] = m["macro_f1"]
    if "composite_score" in m and m["composite_score"] is not None:
        out["fair_composite_score"] = m["composite_score"]
    for lab, v in m.get("per_class", {}).items():
        for k in ("precision", "recall", "f1"):
            out[f"test_{lab}_{k}"] = v[k]
    for lang, v in m.get("per_language_macro_f1", {}).items():
        out[f"test_macro_f1_{lang}"] = v["macro_f1"] if isinstance(v, dict) else v
    for k, v in m.get("inference", {}).items():
        if isinstance(v, (int, float)):
            out[f"inference_{k}"] = v
    for sname, svals in m.get("fair_eval", {}).items():
        key = sname.replace(".csv", "")
        if "macro_f1" in svals and svals["macro_f1"] is not None:
            out[f"fair_{key}_macro_f1"] = svals["macro_f1"]
        if "accuracy" in svals and svals["accuracy"] is not None:
            out[f"fair_{key}_accuracy"] = svals["accuracy"]
        if "recall" in svals and "neutre" in svals["recall"]:
            out[f"fair_{key}_neutre_recall"] = svals["recall"]["neutre"]
    return out


def main():
    dvc = dvc_versions()
    train_csv, test_csv = ROOT / "artifacts/data/train.csv", ROOT / "artifacts/data/test.csv"
    # Are the CSVs on disk byte-identical to what DVC recorded? Recorded as a tag, not asserted: a CSV rebuilt by
    # ml/prepare.py can differ in bytes while holding the same rows (the split sizes are asserted below).
    dvc_match = {f: md5(p) == dvc[f"artifacts/data/{f}"] for f, p in (("train.csv", train_csv), ("test.csv", test_csv))}
    print("CSV bytes identical to dvc.lock:", dvc_match, flush=True)

    print("rebuilding the exact splits (same code as train.py)...", flush=True)
    train, val, test, leakage, sizes = load_splits()
    assert sizes == {"train": 306908, "val": 33761, "test": 84423}, sizes  # same splits the models were evaluated on
    ds = {"train": dataset(train, "avis-train", train_csv),
          "validation": dataset(val, "avis-validation", f"{train_csv} (10% stratified, seed 42)"),
          "test": dataset(test, "avis-test", test_csv)}
    data_tags = {f"data.dvc_md5.{k}": v for k, v in dvc.items()}
    data_tags.update({f"data.digest.{k}": d.digest for k, d in ds.items()})
    data_tags.update({f"data.bytes_match_dvc_lock.{k}": str(v) for k, v in dvc_match.items()})
    extra_eval = json.loads((APP / "docs/darija_eval.json").read_text(encoding="utf-8")) if (APP / "docs/darija_eval.json").exists() else {}

    mlflow.set_experiment("avis-clients")
    registry = json.loads((MODELS / "registry.json").read_text(encoding="utf-8"))
    reg_versions = {v["version"] for v in registry["versions"]}
    fair_eval_doc = json.loads((APP / "docs/fair_eval.json").read_text(encoding="utf-8")) if (APP / "docs/fair_eval.json").exists() else {}
    all_model_dirs = sorted(p for p in MODELS.iterdir() if p.is_dir() and (p / "config.json").exists() and (p / "metrics.json").exists())
    for vdir in all_model_dirs:
        version = vdir.name
        cfg = json.loads((vdir / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((vdir / "metrics.json").read_text(encoding="utf-8"))
        if "fair_eval" not in metrics and version in fair_eval_doc:
            metrics = {**metrics, "fair_eval": fair_eval_doc[version]}
        with mlflow.start_run(run_name=version) as run:
            print(f"  {version}: datasets, params, metrics, artifacts", flush=True)
            for ctx, d in ds.items():
                mlflow.log_input(d, context=ctx)
            mlflow.set_tags({**data_tags, "model_version": version, "classifier": cfg.get("classifier", ""),
                             "in_registry": str(version in reg_versions),
                             "served_default": str(version == registry["active"]), "trained_at": cfg.get("trained_at", ""),
                             "data.split_rule": "val = 10% stratified (seed 42) of train.csv; test = test.csv; "
                                                "rows whose normalized text is in train removed from val/test"})
            params = {"split_train_rows": len(train), "split_val_rows": len(val), "split_test_rows": len(test)}
            params.update({f"leakage_removed_{k}": n for k, n in leakage.items()})
            hp = cfg.get("hyperparameters", {})
            for k, x in (cfg.get("augmentation") or {}).items():  # sentiment-v2/v4: arabizi transliteration + lexicon
                params[f"aug_{k}"] = str(x)[:250]
            if cfg.get("members"):
                params["ensemble_members"] = json.dumps(cfg["members"])[:250]
            if cfg.get("preprocess"):
                params["preprocess"] = cfg["preprocess"]
            params.update({f"hp_{k}": str(x)[:250] for k, x in hp.items()})
            for k in ("base_model", "max_len", "preprocessing", "training", "sklearn_version", "train_rows"):
                if k in cfg:
                    params[k] = str(cfg[k])[:250]
            mlflow.log_params(params)
            mlflow.log_metrics(flat_metrics(metrics))
            ev = extra_eval.get(version, {})  # Darija / arabizi panels from nlp/evaluate_v2.py
            for name in ("arabizi_test", "unseen_vocab", "panel"):
                if name in ev:
                    mlflow.log_metrics({f"darija_{name}_macro_f1": ev[name]["macro_f1"], f"darija_{name}_accuracy": ev[name]["accuracy"]})
            if ev:
                mlflow.set_tag("darija_panels", "arabizi_test = transliterated test rows; unseen_vocab = lexicon entries held out of training; panel = 34 hand-labelled phrases (partly seen)")
            for f in ("config.json", "metrics.json", "confusion_matrix.json", "error_analysis.json"):
                if (vdir / f).exists():
                    mlflow.log_artifact(str(vdir / f), "model_files")
            for doc in ("EVALUATION.md", "MODELS_COMPARISON.md", "darija_eval.json", "fair_eval.json"):
                if (APP / "docs" / doc).exists():
                    mlflow.log_artifact(str(APP / "docs" / doc), "report")
            if cfg.get("type") == "transformer" or "xlmr" in version:
                weights = vdir / cfg.get("weights", "hf") / "model.safetensors"
                if weights.exists():
                    mlflow.set_tags({"weights_path": str(weights.parent), "weights_md5": md5(weights)})
                else:
                    mlflow.set_tag("weights_path", f"{weights.parent} (missing locally)")
            elif cfg.get("type") == "ensemble":
                mlflow.set_tag("ensemble_members", json.dumps(cfg.get("members", [])))
            elif (vdir / "pipeline.joblib").exists():
                import joblib
                pipe = joblib.load(vdir / "pipeline.joblib")
                name = {"svm": "avis-sentiment-svm", "logreg": "avis-sentiment-logreg"}.get(cfg.get("classifier"), version)
                print(f"  {version}: logging sklearn model + registering as {name}", flush=True)
                import sklearn
                # explicit requirements: MLflow's automatic inference spawns a subprocess that hung on Windows
                # cloudpickle: MLflow 3's default (skops) takes hours on the 350k-term TF-IDF vocabulary
                mlflow.sklearn.log_model(pipe, name="model", code_paths=[str(NLP / "avis_nlp")],
                                         serialization_format="cloudpickle",
                                         pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"joblib=={joblib.__version__}",
                                                           f"pandas=={pd.__version__}"],
                                         signature=mlflow.models.infer_signature(["Livraison rapide."], ["positif"]),
                                         registered_model_name=name)
            print(f"{version}: run {run.info.run_id}", flush=True)

    # Back-fill dataset inputs on the earlier ml/ pipeline runs (same train.csv / test.csv, per dvc.lock).
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name("sentiment-comparison")
    if exp:
        full_train = dataset(pd.read_csv(train_csv, keep_default_na=False), "ml-train", train_csv)
        full_test = dataset(pd.read_csv(test_csv, keep_default_na=False), "ml-test", test_csv)
        inputs = [mlflow.entities.DatasetInput(full_train._to_mlflow_entity(), [mlflow.entities.InputTag("mlflow.data.context", "training")]),
                  mlflow.entities.DatasetInput(full_test._to_mlflow_entity(), [mlflow.entities.InputTag("mlflow.data.context", "test")])]
        for r in client.search_runs([exp.experiment_id]):
            if not r.inputs.dataset_inputs:
                client.log_inputs(r.info.run_id, datasets=inputs)
                for k, v in data_tags.items():
                    if k.startswith("data.dvc_md5"):
                        client.set_tag(r.info.run_id, k, v)
                print(f"back-filled datasets on sentiment-comparison/{r.data.tags.get('mlflow.runName')}")


if __name__ == "__main__":
    main()
