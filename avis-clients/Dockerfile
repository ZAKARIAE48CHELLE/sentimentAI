# Deployment image (Cloudflare Containers or any Docker host): API + Streamlit in one container. Build context: avis-clients/.
# Local development keeps using docker-compose.yml.
FROM python:3.13-slim
WORKDIR /app
# XLM-R (1.1 GB, not in git) is not deployed, so torch and transformers are left out.
COPY backend/requirements.txt /tmp/api.txt
COPY frontend/requirements.txt /tmp/ui.txt
RUN grep -vE '^(transformers|sentencepiece|pytest)' /tmp/api.txt > /tmp/api-deploy.txt \
 && pip install --no-cache-dir -r /tmp/api-deploy.txt -r /tmp/ui.txt
COPY backend/app ./backend/app
COPY nlp/avis_nlp ./nlp/avis_nlp
COPY models ./models
COPY samples/reviews_cities.csv samples/make_city_sample.py ./samples/
COPY frontend/.streamlit ./frontend/.streamlit
COPY frontend/streamlit_app.py ./frontend/
COPY frontend/app_pages ./frontend/app_pages
COPY frontend/avis_ui ./frontend/avis_ui
COPY deploy/start.sh ./start.sh
RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data
USER app
ENV PORT=8501
EXPOSE 8501
CMD ["bash", "/app/start.sh"]
