# Training/evaluation image: the API image (scikit-learn 1.7.2, torch, transformers: same versions as serving)
# plus the data tooling. Build: docker build -f avis-clients/nlp/Dockerfile.ml -t avis-ml avis-clients/nlp
FROM avis-clients-api
RUN pip install --no-cache-dir pandas pyyaml "mlflow>=3.1,<4"
WORKDIR /work
