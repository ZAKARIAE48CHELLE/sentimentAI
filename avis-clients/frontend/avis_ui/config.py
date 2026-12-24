"""UI constants and settings read from the environment."""
import os

API_URL = os.getenv("API_URL", "http://localhost:8100").rstrip("/")
CONNECT_TIMEOUT_S = 10
READ_TIMEOUT_S = 600  # a large batch on XLM-R (CPU) can take minutes

MAX_UPLOAD_MB = 5
MAX_TEXT_CHARS = 5000
MAX_META_CHARS = 100

LABELS = ("positif", "neutre", "negatif")
COLORS = {"positif": "#10b981", "neutre": "#f59e0b", "negatif": "#f43f5e"}
ICONS = {"positif": "▲", "neutre": "●", "negatif": "▼"}
BADGE_COLORS = {"positif": "green", "neutre": "orange", "negatif": "red"}

GRANULARITIES = {"day": "Jour", "week": "Semaine", "month": "Mois"}
