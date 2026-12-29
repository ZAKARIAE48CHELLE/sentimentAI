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

The large files are not in git. They are in a private Google Drive folder that DVC uses as its remote
(set in `.dvc/config`). Ask yasmineisak to share the folder with your Google account, then pull the model
weights the app serves:

```bash
git clone https://github.com/ZAKARIAE48CHELLE/sentimentAI.git
cd sentimentAI
pip install "dvc[gdrive]"
dvc pull avis-clients/models/sentiment-xlmr-v3/hf.dvc \
         avis-clients/models/sentiment-v4/pipeline.joblib.dvc \
         avis-clients/models/sentiment-logreg-v4/pipeline.joblib.dvc     # about 1.2 GB
```

DVC opens a browser for the Google sign-in the first time. If Google blocks DVC's default app, create your own
OAuth client ([DVC guide](https://doc.dvc.org/user-guide/data-management/remote-storage/google-drive))
and set it with `--local`, so the secret stays out of git:

```bash
dvc remote modify --local gdrive gdrive_client_id <client-id>
dvc remote modify --local gdrive gdrive_client_secret <client-secret>
```

To retrain, also pull the training data:

```bash
dvc pull data/kaggle.dvc Model/sentiment_dataset.csv.dvc      # about 540 MB
```

Name the targets as above. A plain `dvc pull` also asks for the training outputs in `artifacts/`, which are not in
the remote; rebuild those with `dvc repro`.

## Data and experiment versioning

- **DVC.** It versions the raw data and the training outputs (`dvc.yaml`, `dvc.lock`, `params.yaml`).
  The large files are not in git: they are in the Google Drive remote (see above), and DVC checks them
  against the md5 values in the `.dvc` files.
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

The model weights come from the DVC remote (see above).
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

## Publish on Streamlit Community Cloud

Streamlit Community Cloud runs one Streamlit script, so the root `streamlit_app.py` starts the API inside the
same process and then runs the interface (the Docker image does the same with `avis-clients/deploy/start.sh`).
It installs the root `requirements.txt` (no PyTorch: XLM-R does not fit in Cloud's memory) and serves
`sentiment-ensemble-v4`, whose two v4 files are in git.

Create the app once at https://share.streamlit.io with:

| Setting | Value |
|---|---|
| Repository | `ZAKARIAE48CHELLE/sentimentAI` |
| Branch | `main` |
| Main file path | `streamlit_app.py` |
| Python version (Advanced settings) | 3.13 |

Then, under **Advanced settings → Secrets**, enter (choose your own values; the app refuses to start without them):

```toml
JWT_SECRET = "a long random string, 32 characters or more"
ADMIN_PASSWORD = "..."
ANALYST_PASSWORD = "..."
# optional: DATABASE_URL = "postgresql://..."   # without it, data is in SQLite and lost on each redeploy
# optional: ACTIVE_MODEL = "sentiment-v4"        # default: sentiment-ensemble-v4
```

**CI/CD:** CI (`.github/workflows/ci.yml`) tests every pull request and every push to `main`; Streamlit Cloud
redeploys by itself after each push to `main`. So merge only pull requests whose CI is green.

## Repository layout

| Path | What |
|---|---|
| `avis-clients/` | The application: `frontend/`, `backend/`, `nlp/`, `models/`, `docker-compose.yml` |
| `ml/`, `dvc.yaml`, `params.yaml` | DVC multi-model training pipeline (classic sklearn models + XLM-R) |
| `Model/` | The original training notebook and the Darija dataset (`.dvc`-tracked) |
