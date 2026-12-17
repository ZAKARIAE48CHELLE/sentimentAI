"""Wraps the predictor: chunking, timing, confidence, and turns any predictor failure into 503."""
import time

from app import config
from app.errors import ApiError

CHUNK = 1000


def classify(predictor, texts: list[str]) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    out: list[dict] = []
    try:
        for i in range(0, len(texts), CHUNK):
            out.extend(predictor.predict(texts[i:i + CHUNK]))
        version = predictor.version
    except Exception as e:
        raise ApiError(503, f"Le modèle a échoué ({type(e).__name__})", "MODEL_UNAVAILABLE") from e
    ms = (time.perf_counter() - t0) * 1000
    if len(out) != len(texts):
        raise ApiError(503, "Réponse du modèle incohérente", "MODEL_UNAVAILABLE")
    results = []
    for r in out:
        scores = {k: float(r["scores"].get(k, 0.0)) for k in config.LABELS}
        if r["label"] not in config.LABELS:
            raise ApiError(503, "Label inconnu renvoyé par le modèle", "MODEL_UNAVAILABLE")
        conf = max(scores.values())
        results.append({"label": r["label"], "scores": scores, "confidence": round(conf, 6),
                        "low_confidence": conf < config.LOW_CONFIDENCE_THRESHOLD, "model_version": version})
    return results, round(ms, 3)
