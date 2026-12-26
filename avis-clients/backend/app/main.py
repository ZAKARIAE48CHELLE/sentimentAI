import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config, errors
from app.db import init_db
from app.services import demo
from app.routers import admin, auth, feedback, history, misc, sentiment, twin

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    # load every registered model now so the first request does not pay the load (~3 s SVM, more for XLM-R)
    from app import config
    from app.deps import load_predictor
    for version in [None, *config.available_versions()]:
        try:
            load_predictor(version)
        except Exception:  # missing/corrupt model: the API still starts; that model's endpoints answer 503
            pass
    demo.seed_if_empty(load_predictor, sentiment._store)
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Avis clients — API de classification", version="1.0.0", lifespan=lifespan,
                  description="Classification de sentiment (positif / neutre / negatif), statistiques, jumeau numérique, historique.")
    app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"], expose_headers=["Content-Disposition"])
    errors.install(app)
    for r in (auth, sentiment, feedback, twin, history, admin, misc):
        app.include_router(r.router)
    return app


app = create_app()
