# SentimentAI — classification intelligente des avis clients

Customer reviews in **English, French and Darija/Arabic** are classified as `positif`, `negatif` or
`neutre` with a confidence score. The reviews come from one text, a CSV import or a JSON batch. Each
result is stored, rolled into statistics and a Digital Twin, and can be browsed according to the
user's role. This implements the cahier des charges "Projet 03"
(`Cahier_des_charges_Classification_Intelligente_Avis_Clients.pdf`) **without the LLM part**.

| Layer | Stack |
|---|---|
| Frontend | Streamlit |
| API | FastAPI, SQLAlchemy 2, JWT + bcrypt, pytest |
| Database | PostgreSQL 16 (Docker) |
| Models | scikit-learn (TF-IDF + LinearSVC / LogReg), XLM-RoBERTa (Hugging Face transformers, PyTorch) |
| MLOps | DVC (data + training pipeline), MLflow (experiments, dataset versions, model registry) |
| Runtime | Docker Compose (`db`, `api`, `frontend`) |

## Architecture

```
 data/ (Kaggle EN/FR + Darija)                                         
   │  dvc repro  (dvc.yaml, params.yaml)                               
   ▼                                                                   
 ml/prepare.py ─► artifacts/data/{train,test}.csv ─► ml/train_classic.py ─┐
                                                  └► ml/train_bert.py ───┼─► ml/compare.py ─► comparison.md / best.json
                                                                          │   (every run logged to MLflow)
 avis-clients/nlp/  train.py · evaluate.py · error_analysis.py · log_mlflow.py
   │  leakage-free train/val/test split, one shared normalize()           
   ▼                                                                   
 avis-clients/models/<version>/   registry.json names the active version
   sentiment-v1 (SVM) · sentiment-logreg-v1 · sentiment-xlmr-v1         
   │  mounted read-only                                                
   ▼                                                                   
 FastAPI :8100 ── PostgreSQL :5433                                      
   │  JWT                                                              
   ▼                                                                   
 Streamlit :8501   Classifier · Import CSV · Statistiques · Jumeau numérique · Historique · Modèle · Utilisateurs
```

- **All models stay loaded.** They load at API startup. Each prediction can pick one with `model_version`,
  and `POST /sentiment/compare` runs every model on the same text, so you can see where they disagree.
- **Same preprocessing everywhere.** Training and serving share one function (`avis_nlp/preprocess.py::normalize`).
- **Graceful failure.** If a model can't load, prediction returns 503 and the rest of the app keeps working.

## Models (test set: 84,423 reviews, duplicates across splits removed)

| Version | Model | Macro F1 | Accuracy | 1 review on CPU |
|---|---|---|---|---|
| `sentiment-v1` (active) | TF-IDF word+char → calibrated LinearSVC | 0.804 | 0.815 | ~9 ms |
| `sentiment-logreg-v1` | TF-IDF word+char → Logistic Regression | 0.781 | 0.796 | ~9 ms |
| `sentiment-xlmr-v1` | fine-tuned `xlm-roberta-base` | **0.862** | **0.860** | ~180 ms |

Details: [avis-clients/docs/EVALUATION.md](avis-clients/docs/EVALUATION.md).

Known limitation: the French data has no neutral class. Neutral French sentences tend to come out
`positif`, and test T3 (neutral review) fails on purpose to show it.

## Getting the data and model files

The large files are not in git. Ask for the two zips (`sentimentAI-data.zip`, `sentimentAI-models.zip`),
then unzip both **into the repo root**, keeping the folders they contain:

```bash
git clone https://github.com/ZAKARIAE48CHELLE/sentimentAI.git
cd sentimentAI
# unzip sentimentAI-data.zip and sentimentAI-models.zip here
pip install dvc
dvc status data/kaggle.dvc Model/sentiment_dataset.csv.dvc   # "up to date" = files match
```

The training outputs in `artifacts/` are not in the zips; rebuild them with `dvc repro`.

## Data and experiment versioning

- **DVC.** It versions the raw data and the training outputs (`dvc.yaml`, `dvc.lock`, `params.yaml`).
  The large files are not in git and there is no DVC remote: they are shared as zips (see above),
  and DVC checks them against the md5 values in the `.dvc` files.
- **MLflow** (`mlflow.db` + `mlruns/`) has two experiments:
  - `sentiment-comparison`: the DVC pipeline runs (5 models).
  - `avis-clients`: one run per served model, built by `python avis-clients/nlp/log_mlflow.py`.
    Each run links to the train / validation / test dataset versions, tagged with their DVC md5.
    The script first checks those md5 values against `dvc.lock`.
    The SVM and LogReg models are registered as `avis-sentiment-svm` and `avis-sentiment-logreg`.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
```

## Run

```bash
cd avis-clients
cp .env.example .env                 # change the secrets
docker compose up -d --build         # app http://localhost:8501 · API docs http://localhost:8100/docs
```

The model weights come from `sentimentAI-models.zip` (see above).
Dev users: `admin` / `ADMIN_PASSWORD`, `analyst` / `ANALYST_PASSWORD` (from `.env`).

To rebuild the ML pipeline:

```bash
pip install dvc mlflow scikit-learn transformers torch
dvc repro
```

To run the tests:

```bash
cd avis-clients
python -m pytest backend/tests -q
cd frontend && pip install -r requirements-dev.txt && python -m pytest tests -q
```

The app itself (API, roles, CSV rules, Digital Twin and the T1–T8 test map) is documented in
[avis-clients/README.md](avis-clients/README.md). The shared contract is in
[avis-clients/CONTRACT.md](avis-clients/CONTRACT.md).

## Repository layout

| Path | What |
|---|---|
| `avis-clients/` | The application: `frontend/`, `backend/`, `nlp/`, `models/`, `docker-compose.yml` |
| `ml/`, `dvc.yaml`, `params.yaml` | DVC multi-model training pipeline (classic sklearn models + XLM-R) |
| `Model/` | The original training notebook and the Darija dataset (`.dvc`-tracked) |
