# avis-clients — classification intelligente des avis clients

Implementation of the cahier des charges "Projet 03 — Classification intelligente des avis clients",
**without the LLM part**. Reviews (EN / FR / Darija-Arabic) are classified as `positif`, `negatif` or
`neutre` with confidence scores, stored, aggregated into statistics and a Digital Twin, and browsable
per role. The binding spec for every component is [CONTRACT.md](CONTRACT.md).

## Architecture

```
frontend/  Streamlit (port 8501)
   │  JWT bearer, sent by the Streamlit server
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
cd frontend && pip install -r requirements.txt && streamlit run streamlit_app.py   # http://localhost:8501 (API_URL if the API is elsewhere)
```
API docs: http://localhost:8100/docs. Seeded users: `admin` / `ADMIN_PASSWORD`, `analyst` / `ANALYST_PASSWORD`.

**Full compose**: `docker compose up -d --build`, then http://localhost:8501 (CPU PyTorch in the API image; `models/` and `nlp/` are mounted read-only).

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

Interface tests drive every Streamlit page against the real API, with keyword rules in place of the models:

```bash
cd avis-clients/frontend
pip install -r requirements-dev.txt               # the API packages can live in another environment: set API_PYTHON to its python
python -m pytest tests -q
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
| GET | /digital-twin/state (`granularity=auto\|day\|week\|month`) | 200 | 400, 401, 422 |
| POST | /digital-twin/refresh | 201 | 401 |
| GET | /digital-twin/history, /digital-twin/diff | 200 | 401, 404 |
| GET | /digital-twin/forecast | 200 | 400, 401, 422 (`INSUFFICIENT_HISTORY`) |
| GET | /digital-twin/alerts | 200 | 400, 401, 422 |
| POST | /digital-twin/simulate (4 types) | 201 | 401, 404, 422, 503 |
| GET | /digital-twin/scenarios, /scenarios/{id}, /scenarios/compare?ids= | 200 | 400, 401, 404 |
| POST | /digital-twin/scenarios/{id}/rerun | 201 | 401, 404 |
| DELETE | /digital-twin/scenarios/{id} (author or admin) | 204 | 401, 403, 404 |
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

Everything is computed from the stored predictions; nothing is mocked. Three kinds of data are kept visibly
apart: **OBSERVÉ** (real predictions), **PROJETÉ** (statistical trend) and **SIMULÉ** (hypothetical scenario).

- **Observed state**: counts, shares with 95 % Wilson intervals, satisfaction index (% positive − % negative),
  mean confidence, low-confidence share, models in scope, by period (day / week / month / auto), source and
  product, plus data-quality warnings (e.g. fewer than 30 reviews). A snapshot is written after each validated
  import or prediction (`POST /digital-twin/refresh` forces one); `/history` and `/diff` show how the twin evolved.
- **Trend projection** (`/forecast`): weighted linear trend of each share (weights = volume) with 95 % prediction
  intervals and a significance test per slope. It is back-tested on the last periods against "carry the last value
  forward" and flagged `reliable: false` when it does not beat that baseline. At least 5 periods are required (422 otherwise).
- **Alerts** (`/alerts`): global / per-source / per-product negative share above a threshold (critical when the whole
  95 % interval exceeds it), and periods or segments that differ significantly from the rest (two-proportion z-test,
  iterative so one outlier does not make every other group look abnormal). Favourable differences are information, not alarms.
- **Scenarios** (`/simulate`), saved separately with parameters, author and date, never changing observed data:
  `add_reviews` (+N % of a class), `shift_share` (move X pp), `reach_target` (how many extra reviews bring a class to X %,
  solved exactly), `model_counterfactual` (a deterministic sample of real reviews is reclassified by another registered
  model: distribution, agreement rate, class-to-class transitions). Scenarios can be compared (2–6), replayed on today's
  data (`rerun`) and deleted by their author or an admin.

Real-data demo: `samples/airline_tweets_real.csv` holds 8,000 genuine airline tweets (Kaggle "Twitter US Airline
Sentiment", Feb 2015, 8 days, 6 airlines). Import it from the "Import CSV" page, then open "Jumeau numérique".
The labels come from the served classifier (≈ 83 % accurate on these tweets against the dataset's own labels, neutrals
under-detected), so the shares are estimates, not ground truth. The confusion matrix measured on the training corpus
was tried as a correction and made the shares worse on these tweets, so it is deliberately not applied.

## Darija en lettres latines (arabizi) : `sentiment-v2`

**Problème :** les jeux publics contiennent presque aucun darija latin (37 lignes sur 57 713). « 9lawi », « webi tabon », « din d yemak » étaient classés au hasard.

**Correctif (`nlp/train_v2.py`, `nlp/arabizi.py`, `nlp/darija_seed.py`) :**
1. `normalize_v2` ajoute l'orthographe canonique des mots arabizi (9→q, 7→h, 3→a…) sans toucher à `normalize` (v1 reste utilisable).
2. ~20 000 avis darija en écriture arabe (étiquettes réelles, train uniquement) sont translittérés en lettres latines avec une orthographe aléatoire.
3. Un lexique **écrit à la main par l'assistant** (insultes, compliments, phrases neutres) est ajouté. Il n'a **pas** été validé par un locuteur natif : à relire et compléter. 25 % des entrées sont exclues de l'entraînement.

**Résultats mesurés (`nlp/evaluate_v2.py`, `docs/darija_eval.json`), v1 → v2 SVM (F1 macro) :**

| Jeu | v1 | v2 |
|---|---|---|
| Test général (84 423 avis, inchangé) | 0,804 | 0,803 |
| Darija arabe translittéré (test) | 0,485 | 0,605 |
| Mots du lexique jamais vus à l'entraînement | 0,487 | 0,766 |
| 34 phrases libres (en partie vues) | 0,522 | 1,000 (indicatif) |

Seule la ligne « jamais vus » mesure honnêtement la généralisation ; les 34 phrases partagent des mots avec l'entraînement. Les performances sur du vrai darija latin (réseaux sociaux) restent à valider avec un jeu annoté par des humains. `sentiment-v2` est le modèle actif ; `sentiment-v1` reste sélectionnable.

**Boucle d'amélioration :** « Classer un avis » permet de corriger la classe (`POST /sentiment/feedback`). `GET /sentiment/feedback/stats` donne le taux de désaccord par modèle, `GET /sentiment/feedback/export` (admin) produit `feedback_export.csv` ; placé à côté de `models/`, il est utilisé par `train_v2.py` au prochain entraînement.

**Jumeau numérique, 2 simulations de plus :** `inject_reviews` (vos textes classés par le vrai modèle) et `monte_carlo` (tirages Dirichlet + multinomiale, probabilité de dépasser un seuil de négatifs).

Entraîner : `docker build -f nlp/Dockerfile.ml -t avis-ml nlp` puis lancer `train_v2.py`, `evaluate_v2.py`, `metrics_v2.py` dans cette image (même scikit-learn que l'API).

## MLflow : voir et comparer les modèles

Serveur MLflow (service `mlflow` de `docker-compose.yml`) : **http://localhost:5000** (`docker compose up -d mlflow`). Les données sont conservées dans le volume `mlflowdata`.

Expérience `avis-clients` : un run par modèle (`sentiment-v1`, `sentiment-logreg-v1`, `sentiment-xlmr-v1`, `sentiment-v2`, `sentiment-logreg-v2`) avec :
- les jeux train / validation / test (empreinte, nombre de lignes) et les versions DVC en tags ;
- les hyperparamètres, l'augmentation arabizi de v2 (`aug_*`) ;
- les métriques de test (accuracy, F1 macro, par classe, par langue, temps d'inférence) et les métriques darija `darija_arabizi_test_*`, `darija_unseen_vocab_*`, `darija_panel_*` ;
- les artefacts (config, matrice de confusion, `EVALUATION.md`, `darija_eval.json`).

Les pipelines scikit-learn sont enregistrés dans le **Model Registry** (`avis-sentiment-svm`, `avis-sentiment-logreg` : v1 puis v2). Les poids XLM‑R (1,1 Go) ne sont pas copiés : le run garde leur chemin et leur md5.

Pour comparer : onglet « Model training » → *Training runs* → cocher les runs → *Compare*, ou la vue graphique.

Remplir / mettre à jour (après un réentraînement) :
```powershell
docker build -f nlp/Dockerfile.ml -t avis-ml nlp
docker run --rm --network avis-clients_default -v "${PWD}/..:/work" -w /work/avis-clients/nlp -e PYTHONPATH=/work/avis-clients/nlp -e MLFLOW_TRACKING_URI=http://mlflow:5000 --entrypoint python avis-ml log_mlflow.py
```
Relancer le script ajoute de nouveaux runs ; supprimez les anciens dans l'interface si besoin. Sans `MLFLOW_TRACKING_URI`, le script écrit dans `mlflow.db` à la racine du dépôt.

Note : les CSV `train.csv`/`test.csv` régénérés par `ml/prepare.py` ont les mêmes lignes (tailles vérifiées) mais pas les mêmes octets que ceux de `dvc.lock` ; le tag `data.bytes_match_dvc_lock.*` le signale (`False` ici).
