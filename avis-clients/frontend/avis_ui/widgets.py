"""Small Streamlit pieces shared by the pages."""
from contextlib import contextmanager

import pandas as pd
import streamlit as st

from avis_ui.client import ApiError
from avis_ui.config import BADGE_COLORS, ICONS, LABELS
from avis_ui.fmt import dec, esc, fmt_date, num

OBSERVED = ":blue-badge[OBSERVÉ — données réelles]"
SIMULATED = ":violet-badge[SIMULÉ — scénario hypothétique]"
PROJECTED = ":orange-badge[PROJETÉ — tendance statistique, pas une certitude]"
MAX_ERRORS_SHOWN = 20


def label_badge(label: str) -> str:
    return f":{BADGE_COLORS[label]}-badge[{ICONS[label]} {label}]"


def local_date(iso: str | None) -> str:
    """Date in the browser's time zone (UTC when it is unknown)."""
    return fmt_date(iso, st.context.timezone)


def _error_line(e: dict) -> str:
    where = e.get("field") or ".".join(str(x) for x in e.get("loc", []))
    line = f"Ligne {e['line']} — " if e.get("line") else ""
    return f"- {line}{esc(where)} : {esc(e.get('message') or e.get('msg') or '')}"


def show_error(error: ApiError) -> None:
    lines = [_error_line(e) for e in error.errors[:MAX_ERRORS_SHOWN] if isinstance(e, dict)]
    st.error("\n".join([esc(str(error)), "", *lines]) if lines else esc(str(error)))


@contextmanager
def api_errors():
    """Show a failed API call where it happened; the rest of the page still renders."""
    try:
        yield
    except ApiError as e:
        show_error(e)


def chart(built: tuple[dict, str], height: int = 300, key: str | None = None) -> None:
    option, alt = built
    st.echarts_chart(option, height=height, alt=alt, key=key)


def kpis(items: list[dict]) -> None:
    """items: {"label", "value", "sub"?, "spark"?}"""
    with st.grid(len(items), min_column_width=170):
        for it in items:
            with st.container(border=True, height="stretch"):
                st.metric(it["label"], it["value"], chart_data=it.get("spark") or None, chart_type="area")
                if it.get("sub"):
                    st.caption(it["sub"])


def model_select(info: dict | None, key: str, default_label: str = "Par défaut") -> str | None:
    """Returns a version, or None for the active model. Unavailable models are listed but cannot be picked."""
    versions = (info or {}).get("versions", [])
    loaded = {v["version"]: v for v in versions if v["loaded"]}

    def text(version: str) -> str:
        if not version:
            return f"{default_label} ({(info or {}).get('active_version') or '…'})"
        v = loaded[version]
        f1 = (v.get("metrics") or {}).get("macro_f1")
        return f"{version} — {v['classifier']}" + (f" (F1 macro test {dec(f1)})" if f1 is not None else "")

    missing = [v["version"] for v in versions if not v["loaded"]]
    picked = st.selectbox("Modèle", ["", *loaded], format_func=text, key=key,
                          help=f"Indisponibles : {', '.join(missing)}" if missing else None)
    return picked or None


def shares_table(caption: str, head: str, rows: list[tuple[str, dict]]) -> None:
    df = pd.DataFrame([{head: k, "Total": v["total"], "Indice": v["index"],
                        **{c: val for lab in LABELS for c, val in ((lab, v["counts"][lab]), (f"{lab} (%)", v["shares"][lab]))}} for k, v in rows])
    st.markdown(f"**{caption}**")
    if df.empty:
        st.caption("Aucune donnée.")
        return
    st.dataframe(df, hide_index=True, alt=f"{caption} : {num(len(df))} lignes", column_config=percent_columns([f"{lab} (%)" for lab in LABELS]))


def percent_columns(names: list[str]) -> dict:
    return {n: st.column_config.NumberColumn(format="%.2f %%") for n in names}


def exports(name: str, csv: bytes, json: bytes, key: str) -> None:
    with st.container(horizontal=True):
        st.download_button("Exporter CSV", csv, f"{name}.csv", "text/csv", key=f"{key}_csv", icon=":material/download:", on_click="ignore")
        st.download_button("Exporter JSON", json, f"{name}.json", "application/json", key=f"{key}_json", icon=":material/download:", on_click="ignore")
