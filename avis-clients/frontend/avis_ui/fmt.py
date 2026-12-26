"""French number/date formatting and safe exports. Pure functions."""
import csv
import io
import json
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DASH = "—"
_THIN = "\u202f"
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")


def _fr(text: str) -> str:
    return text.replace(",", _THIN).replace(".", ",")


def _sign(v) -> str:
    return "+" if v > 0 else "−" if v < 0 else "±"


def dec(v, digits: int = 4) -> str:
    """At most `digits` decimals, trailing zeros removed."""
    if v is None:
        return DASH
    if not isinstance(v, (int, float)):
        return str(v)
    text = f"{v:,.{digits}f}"
    return _fr(text.rstrip("0").rstrip(".") if "." in text else text)


def num(v) -> str:
    return dec(v, 3)


def pct(v) -> str:
    return DASH if v is None else f"{_fr(f'{v:,.2f}')} %"


def ratio(v, digits: int = 1) -> str:
    """0.873 -> 87,3 %"""
    return DASH if v is None else f"{_fr(f'{v * 100:,.{digits}f}')} %"


def signed(v) -> str:
    return DASH if v is None else f"{_sign(v)}{dec(abs(v), 2)}"


def delta_pp(v) -> str:
    return DASH if v is None else f"{_sign(v)}{_fr(f'{abs(v):,.2f}')} pp"


def p_value(v) -> str:
    if v is None:
        return DASH
    return "< 0,001" if v < 0.001 else dec(v, 4)


def fmt_date(iso: str | None, tz: str | None = None) -> str:
    if not iso:
        return DASH
    d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    d = d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    try:
        zone = ZoneInfo(tz) if tz else timezone.utc
    except (ZoneInfoNotFoundError, ValueError):
        zone = timezone.utc
    return d.astimezone(zone).strftime("%d/%m/%Y %H:%M:%S")


def esc(text) -> str:
    """Escape user-written text before it goes into st.markdown."""
    return _MD_SPECIAL.sub(r"\\\1", str(text)).replace("\n", " ")


def fmt_params(params: dict | None) -> str:
    """Scenario parameters on one line; long lists (injected reviews) are summarised."""
    shown = {k: v for k, v in (params or {}).items() if k not in ("name", "type") and v not in (None, "")}
    return ", ".join(f"{k}={f'{len(v)} avis' if isinstance(v, list) else v}" for k, v in shown.items())


def _cell(v):
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v  # spreadsheet formula-injection guard, same rule as the API export
    return "" if v is None else v


def to_csv(headers: list[str], rows: list[list]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows([_cell(c) for c in row] for row in rows)
    return buf.getvalue().encode("utf-8-sig")


def to_json(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
