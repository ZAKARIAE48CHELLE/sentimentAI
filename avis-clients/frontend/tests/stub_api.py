"""The real FastAPI backend with keyword rules in place of the trained models (not stored in git).

Run by conftest.py: python stub_api.py PORT. `sentiment-xlmr-v1` stays unavailable on purpose, to test that state.
"""
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[2]  # avis-clients/
sys.path.insert(0, str(ROOT / "backend"))

from app import config, deps  # noqa: E402
from app.main import create_app  # noqa: E402

UNAVAILABLE = "sentiment-ensemble-v4"
NEGATIVE = ("bad", "nul", "mauvais", "horrible")
POSITIVE = ("good", "super", "bien", "excellent")


class KeywordPredictor:
    labels = list(config.LABELS)

    def __init__(self, version: str):
        self.version = version

    def _label(self, text: str) -> str:
        if any(w in text for w in NEGATIVE):
            return "negatif"
        if any(w in text for w in POSITIVE):
            return "positif"
        return "positif" if self.version.endswith("logreg-v4") else "neutre"  # one model disagrees on neutral text

    def predict(self, texts: list[str]) -> list[dict]:
        out = []
        for text in (t.lower() for t in texts):
            top = 0.5 if "peut-être" in text else 0.8
            label = self._label(text)
            out.append({"label": label, "scores": {k: top if k == label else (1 - top) / 2 for k in config.LABELS}})
        return out


def fill_predictors() -> None:
    from app.errors import ApiError

    active = config.registry()["active"]
    for version in config.available_versions():
        if version != UNAVAILABLE:
            deps._predictors[version] = KeywordPredictor(version)
    deps._predictors[""] = KeywordPredictor(active)

    orig_load = deps.load_predictor

    def _stub_load(version: str | None = None):
        if version == UNAVAILABLE:
            raise ApiError(503, f"Modèle indisponible ({version})", "MODEL_UNAVAILABLE")
        return orig_load(version)

    deps.load_predictor = _stub_load
    from app.routers import sentiment as sentiment_router
    sentiment_router.load_predictor = _stub_load


if __name__ == "__main__":
    fill_predictors()
    app = create_app()
    app.dependency_overrides[deps.get_predictor_loader] = lambda: deps.load_predictor
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
