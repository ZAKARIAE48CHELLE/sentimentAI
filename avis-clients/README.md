# avis-clients — classification intelligente des avis clients

Implementation of the cahier des charges "Projet 03 — Classification intelligente des avis clients",
**without the LLM part**. Reviews (EN / FR / Darija-Arabic) are classified as `positif`, `negatif` or
`neutre` with confidence scores, stored, aggregated into statistics and a Digital Twin, and browsable
per role. The binding spec for every component is [CONTRACT.md](CONTRACT.md).

## Architecture

```
frontend/  Vite + React + Recharts (port 5173)
   │  JWT bearer
backend/   FastAPI (port 8100) ── services: classifier, csv_import, analytics, twin
   │                 │
PostgreSQL (5433)   nlp/avis_nlp  (normalize + SentimentPredictor)  ──>  models/<version>/
```

| Version | Model | Macro F1 |
|---|---|---|
| `sentiment-v1` (active) | TF-IDF → calibrated LinearSVC (`pipeline.joblib`) | 0.804 |
| `sentiment-logreg-v1` | TF-IDF → Logistic Regression (`pipeline.joblib`) | 0.781 |
| `sentiment-xlmr-v1` | fine-tuned XLM-RoBERTa (`hf/`, `config.json` has `"type": "transformer"`) | 0.862 |


- One preprocessing function (`nlp/avis_nlp/preprocess.py::normalize`) is used for training and serving.
- `models/registry.json` names the active version and lists all versions. Each version folder holds the
  model (sklearn Pipeline or Hugging Face weights), `config.json`, metrics and the confusion matrix.
- Every model is preloaded at startup. `model_version` on predict/batch picks one (unknown version: 404
  `MODEL_NOT_FOUND`), and `POST /sentiment/compare` runs all models on one text without storing anything.
  The UI has a model picker, a compare table and a per-model metrics page.
- If the model cannot load, prediction endpoints return 503 and everything else keeps working.

## Run

Copy `.env.example` to `.env` and change the secrets.

**Local (DB in Docker, rest native)**
```bash
docker compose up -d db
cd backend && pip install -r requirements.txt && uvicorn app.main:app --port 8100 --reload
cd frontend && npm install && npm run dev        # http://localhost:5173
```
API docs: http://localhost:8100/docs. Seeded users: `admin` / `ADMIN_PASSWORD`, `analyst` / `ANALYST_PASSWORD`.

**Full compose**: `docker compose up -d --build` (CPU PyTorch in the API image; `models/` and `nlp/` are mounted read-only).

**MLflow**: `python nlp/log_mlflow.py` logs one run per model to the experiment `avis-clients`. Each run is linked
to the train/validation/test dataset versions (checked against the DVC md5 in `dvc.lock`), and the sklearn
models are registered. View the runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db` from the repo root.

## Train and evaluate

```bash
cd nlp && pip install -r requirements.txt
python train.py           # LogReg vs calibrated LinearSVM, TF-IDF fit on train only, writes models/sentiment-vN
python evaluate.py        # metrics, confusion matrix, inference time (1 review, 1 000 batch), XLM-R row
python error_analysis.py  # errors by negation, sarcasm, emojis, typos, slang, short, mixed
```
Results: [docs/EVALUATION.md](docs/EVALUATION.md). Main metric: macro F1.

## Tests

```bash
cd avis-clients
python -m pytest backend/tests -q                 # SQLite temp DB, fake predictor
python -m pytest backend/tests -q -m real_model   # real model only (skipped if models/registry.json is missing)
DATABASE_URL=postgresql+psycopg://avis:avis@localhost:5433/avis_test python -m pytest backend/tests -q   # on PostgreSQL: use the separate avis_test DB, never the dev DB
```

| # | Cahier des charges test | Where |
|---|---|---|
| T1 | Positive review | `test_auth_predict.py::test_t1_*`, `test_real_model.py` |
| T2 | Negative review | `test_auth_predict.py::test_t2_*`, `test_real_model.py` |
| T3 | Neutral review | `test_auth_predict.py::test_t3_*`, `test_real_model.py` |
| T4 | CSV with valid + invalid lines | `test_batch.py::test_t4_mixed_csv` |
| T5 | Large batch (10 000 rows), over limit, oversize file -> 413 | `test_batch.py::test_t5_*` |
| T6 | LLM summary | **out of scope** (LLM part excluded) |
| T7 | Simulation +10 % negative reviews, observed data unchanged | `test_stats_twin.py::test_t7_*` |
| T8 | History refused without rights (401 / 403) | `test_history_admin.py::test_t8_*` |

## API

Errors: `{"detail", "code", "errors"?}`. All endpoints except `/health` and `/auth/login` need a bearer token.

| Method | Path | Success | Errors |
|---|---|---|---|
| POST | /auth/login | 200 | 401, 422 |
| GET | /auth/me | 200 | 401 |
| POST | /sentiment/predict (`?model_version=`) | 200 | 401, 404, 422, 503 |
| POST | /sentiment/compare | 200 | 401, 422 |
| POST | /sentiment/batch (CSV file or JSON) | 201 | 400, 401, 413, 422, 503 |
| GET | /sentiment/statistics | 200 | 400, 401, 422 |
| GET | /digital-twin/state | 200 | 401 |
| POST | /digital-twin/simulate | 201 | 401, 422 |
| GET | /digital-twin/scenarios, /digital-twin/scenarios/{id} | 200 | 401, 404 |
| GET | /history | 200 | 401, 403, 422 |
| GET | /history/export?format=csv | 200 | 401, 403 |
| GET | /history/jobs/{job_id} | 200 | 401, 403, 404 |
| GET/POST/PATCH | /admin/users[/{id}] | 200 / 201 | 401, 403, 404, 422 |
| GET | /models/info | 200 | 401 |
| GET | /health | 200 | — |

Any unhandled error returns 500 with no stack trace and no review text.

## Roles

| Action | analyst | admin |
|---|---|---|
| predict, batch, statistics, twin state, simulate, scenarios, models info | yes | yes |
| history / export of own rows | yes | yes |
| history of all users (`scope=all`, other `user_id`) | 403 | yes |
| user management (`/admin/users`) | 403 | yes |

Checked server-side; the UI only hides what is forbidden.

## CSV import

UTF-8 (BOM allowed), comma separated, header required. Required column `text`; optional `id`, `date`
(YYYY-MM-DD), `source`, `product`; other columns ignored. Limits: 5 MB and 10 000 data rows (else 413
before processing). Invalid rows (empty text, text > 5 000 chars, bad date, source/product > 100 chars)
are reported with their file line (header = line 1) and skipped; the rest of the batch is processed.
No valid row -> 422. Examples in `samples/` (`python samples/make_samples.py --oversize` builds a >5 MB file).

## Digital Twin

- **Observed state**: counts and shares per class, by period (month), source and product, computed from
  real stored predictions. A snapshot is written after each validated import or prediction.
- **Simulations** (`add_reviews`: add N % reviews of a class; `shift_share`: move percentage points
  between classes) are compared with the observed state in percentage points, saved in their own table
  with parameters, date and author, never change real data, and are labelled "SIMULÉ" in the UI.
