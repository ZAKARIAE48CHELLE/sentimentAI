"""SentimentPredictor: loads a versioned model from models/<version>/.

Two kinds, chosen by models/<version>/config.json "type":
- sklearn (default): pipeline.joblib, a full Pipeline that applies avis_nlp.preprocess.normalize itself.
- transformer: a fine-tuned Hugging Face model in <version>/<weights>; it gets the raw text, exactly as
  during fine-tuning (the tokenizer is its preprocessing), and its English labels are mapped to French.
"""
import json
from pathlib import Path

import joblib

LABELS = ["negatif", "neutre", "positif"]
_EN_FR = {"negative": "negatif", "neutral": "neutre", "positive": "positif"}


class ModelUnavailable(RuntimeError):
    pass


class _TransformerPipeline:
    """Gives a Hugging Face classifier the same classes_ / predict_proba surface as an sklearn Pipeline."""

    def __init__(self, path, max_len, batch_size=32):
        import torch  # imported here so sklearn-only deployments don't need torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        self.classes_ = [_EN_FR.get(self.model.config.id2label[i], self.model.config.id2label[i])
                         for i in range(self.model.config.num_labels)]
        self.max_len, self.batch_size = max_len, batch_size

    def predict_proba(self, texts):
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i:i + self.batch_size], truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt").to(self.device)
                out.extend(self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().tolist())
        return out


class _EnsemblePipeline:
    """Weighted soft-voting ensemble over existing versioned models (no duplicate weights on disk)."""

    def __init__(self, models_dir, members):
        import numpy as np

        self.np = np
        self.models = []
        total_w = sum(float(m["weight"]) for m in members if float(m["weight"]) > 0)
        if total_w <= 0:
            raise ModelUnavailable("ensemble has no positive weights")
        for m in members:
            w = float(m["weight"])
            if w <= 0:
                continue
            self.models.append((SentimentPredictor(models_dir, m["version"]), w / total_w))
        self.classes_ = list(LABELS)

    def predict_proba(self, texts):
        acc = self.np.zeros((len(texts), len(self.classes_)), dtype=self.np.float64)
        for model, w in self.models:
            preds = model.predict(texts)
            for i, p in enumerate(preds):
                for j, lab in enumerate(self.classes_):
                    acc[i, j] += w * p["scores"][lab]
        return acc.tolist()


class SentimentPredictor:
    def __init__(self, models_dir, version=None):
        models_dir = Path(models_dir)
        try:
            if version is None:
                version = json.loads((models_dir / "registry.json").read_text(encoding="utf-8"))["active"]
            cfg_path = models_dir / version / "config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
            if cfg.get("type") == "transformer":
                self.pipeline = _TransformerPipeline(models_dir / version / cfg.get("weights", "hf"),
                                                     int(cfg.get("max_len", 128)))
            elif cfg.get("type") == "ensemble":
                self.pipeline = _EnsemblePipeline(models_dir, cfg["members"])
            else:
                self.pipeline = joblib.load(models_dir / version / "pipeline.joblib")
            classes = [str(c) for c in self.pipeline.classes_]
        except Exception as exc:  # missing file, corrupt pickle, bad registry, torch/transformers missing
            raise ModelUnavailable(f"cannot load model {version!r}: {type(exc).__name__}") from exc
        if sorted(classes) != LABELS:
            raise ModelUnavailable(f"unexpected classes {classes}")
        self.version = version
        self.labels = classes

    def predict(self, texts):
        if not texts:
            return []
        try:
            proba = self.pipeline.predict_proba([str(t) for t in texts])
        except Exception as exc:
            raise ModelUnavailable(f"prediction failed: {type(exc).__name__}") from exc
        out = []
        for row in proba:
            scores = {lab: float(p) for lab, p in zip(self.labels, row)}
            out.append({"label": max(scores, key=scores.get), "scores": scores})
        return out
