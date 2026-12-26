"""CSV / JSON batch parsing: size limits first, then structure, then per-row validation (bad rows skipped)."""
import csv
import io
import re
from datetime import date

from fastapi import UploadFile

from app import config
from app.errors import ApiError
from app.services.geo import canonical_city

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


async def read_limited(upload: UploadFile) -> bytes:
    buf, size = [], 0
    while chunk := await upload.read(64 * 1024):
        size += len(chunk)
        if size > config.MAX_UPLOAD_BYTES:
            raise ApiError(413, f"Fichier trop volumineux (max {config.MAX_UPLOAD_BYTES} octets)", "FILE_TOO_LARGE")
        buf.append(chunk)
    return b"".join(buf)


def parse_csv(data: bytes) -> list[tuple[int, dict]]:
    """-> [(file_line, raw_row_dict)]; header = line 1."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ApiError(400, "Le fichier n'est pas encodé en UTF-8", "NOT_UTF8")
    if "\x00" in text:
        raise ApiError(400, "Le fichier n'est pas un CSV texte", "NOT_CSV")
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader, None)
        if not header:
            raise ApiError(422, "Fichier vide : ligne d'en-tête requise", "MISSING_HEADER")
        header = [h.strip().lower() for h in header]
        if "text" not in header:
            raise ApiError(422, "Colonne obligatoire 'text' absente de l'en-tête", "MISSING_TEXT_COLUMN",
                           errors=[{"line": 1, "field": "text", "message": "colonne absente"}])
        rows, start = [], reader.line_num + 1
        for values in reader:
            line, start = start, reader.line_num + 1
            if not any(v.strip() for v in values):
                continue  # blank line
            rows.append((line, dict(zip(header, values))))
            if len(rows) > config.MAX_BATCH_ROWS:
                raise ApiError(413, f"Trop de lignes (max {config.MAX_BATCH_ROWS})", "TOO_MANY_ROWS")
    except csv.Error as e:
        raise ApiError(400, f"CSV mal formé : {e}", "MALFORMED_CSV")
    return rows


def validate_row(line: int, raw: dict) -> tuple[dict | None, list[dict]]:
    errs = []

    def s(key):
        v = raw.get(key)
        return v.strip() if isinstance(v, str) else (None if v is None else str(v).strip())

    text = s("text")
    if not text:
        errs.append({"line": line, "field": "text", "message": "texte vide"})
    elif len(text) > 5000:
        errs.append({"line": line, "field": "text", "message": "texte > 5000 caractères"})
    period = None
    if d := s("date"):
        try:
            if not DATE_RE.match(d):
                raise ValueError
            period = date.fromisoformat(d)
        except ValueError:
            errs.append({"line": line, "field": "date", "message": "date invalide (attendu YYYY-MM-DD)"})
    for f in ("source", "product", "city", "ville"):
        if (v := s(f)) and len(v) > 100:
            errs.append({"line": line, "field": f, "message": f"{f} > 100 caractères"})
    ext = s("id")
    if ext and len(ext) > 100:
        errs.append({"line": line, "field": "id", "message": "id > 100 caractères"})
    if errs:
        return None, errs
    return {"line": line, "text": text, "source": s("source") or None, "product": s("product") or None,
            "city": canonical_city(s("city") or s("ville")),
            "period_date": period, "external_id": ext or None}, []


assert validate_row(2, {"text": " ok ", "date": "2026-02-30"})[1][0]["field"] == "date"
assert validate_row(2, {"text": "ok", "date": "2026-02-03"})[0]["period_date"] == date(2026, 2, 3)
