"""Page-wide look. Colours and fonts are in .streamlit/config.toml; only what the theme cannot express is here."""
import streamlit as st

CSS = """
.block-container { padding-top: 2.2rem; max-width: 1280px; }
h1 { background: linear-gradient(90deg, #4f46e5, #0ea5e9); -webkit-background-clip: text; background-clip: text;
     -webkit-text-fill-color: transparent; letter-spacing: -0.02em; }
[data-testid="stMetric"] { padding: 0.1rem 0.2rem; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { font-weight: 700; white-space: normal; }
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] { background: #ffffff; box-shadow: 0 8px 24px -18px rgba(15, 23, 42, 0.35); }
.stButton button, .stFormSubmitButton button, .stDownloadButton button { transition: transform .12s ease, box-shadow .12s ease; }
.stButton button:hover, .stFormSubmitButton button:hover { transform: translateY(-1px); box-shadow: 0 6px 14px -8px rgba(79, 70, 229, 0.7); }
[data-testid="stPlotlyChart"] { border-radius: 14px; overflow: hidden; box-shadow: 0 14px 34px -20px rgba(15, 23, 42, 0.8); }
"""


def apply() -> None:
    st.html(f"<style>{CSS}</style>")
