# MLflow tracking server + model registry UI (http://localhost:5000). Same MLflow major as nlp/Dockerfile.ml.
FROM python:3.12-slim
RUN pip install --no-cache-dir "mlflow>=3.1,<4"
WORKDIR /mlflow
EXPOSE 5000
