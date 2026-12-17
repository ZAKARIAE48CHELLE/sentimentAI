from conftest import csv_bytes, upload


def test_t4_mixed_csv(client, analyst_h):
    data = csv_bytes([
        "great product,2026-01-05,web,p1",      # line 2 ok
        ",2026-01-05,web,p1",                   # line 3 empty text
        "bad one,2026-13-45,web,p1",            # line 4 bad date
        "x" * 5001 + ",2026-01-05,web,p1",      # line 5 too long
        "fine,2026-01-05," + "s" * 101 + ",p1", # line 6 long source
        "terrible,2026-01-06,store,p2",         # line 7 ok
    ])
    r = upload(client, analyst_h, data)
    assert r.status_code == 201, r.text
    b = r.json()
    assert (b["total_rows"], b["valid_rows"], b["invalid_rows"]) == (6, 2, 4)
    assert sorted(e["line"] for e in b["errors"]) == [3, 4, 5, 6]
    assert {e["line"]: e["field"] for e in b["errors"]}[4] == "date"
    assert [x["line"] for x in b["results"]] == [2, 7]
    h = client.get("/history", headers=analyst_h, params={"job_id": b["job_id"]}).json()
    assert h["total"] == 2
    job = client.get(f"/history/jobs/{b['job_id']}", headers=analyst_h)
    assert job.status_code == 200


def test_bom_and_extra_columns(client, analyst_h):
    data = "﻿text,extra\ngood,zzz\n".encode("utf-8")
    r = upload(client, analyst_h, data)
    assert r.status_code == 201 and r.json()["valid_rows"] == 1


def test_json_batch(client, analyst_h):
    r = client.post("/sentiment/batch", headers=analyst_h,
                    json={"reviews": [{"text": "good"}, {"text": "bad", "source": "x"}]})
    assert r.status_code == 201 and r.json()["valid_rows"] == 2


def test_t5_large_batch_within_limit(client, analyst_h):
    rows = [f"review number {i} good" for i in range(10_000)]
    r = upload(client, analyst_h, csv_bytes(rows, header="text"))
    assert r.status_code == 201, r.text[:300]
    assert r.json()["valid_rows"] == 10_000


def test_t5_too_many_rows_413(client, analyst_h):
    r = upload(client, analyst_h, csv_bytes(["ok"] * 10_001, header="text"))
    assert r.status_code == 413


def test_t5_oversize_file_413(client, analyst_h):
    data = csv_bytes(["y" * 4000] * 1400, header="text")  # ~5.6 MB, < 10k rows
    assert len(data) > 5 * 1024 * 1024
    assert upload(client, analyst_h, data).status_code == 413


def test_json_too_many_413(client, analyst_h):
    r = client.post("/sentiment/batch", headers=analyst_h,
                    json={"reviews": [{"text": "a"}] * 10_001})
    assert r.status_code == 413


def test_missing_text_header_422(client, analyst_h):
    assert upload(client, analyst_h, b"comment\nhello\n").status_code == 422


def test_zero_valid_rows_422(client, analyst_h):
    r = upload(client, analyst_h, csv_bytes([",2026-01-01,web,p1"]))
    assert r.status_code == 422
    assert r.json().get("errors")


def test_not_utf8_400(client, analyst_h):
    assert upload(client, analyst_h, "text\ncaf\xe9\n".encode("latin-1")).status_code == 400


def test_unknown_job_404(client, analyst_h):
    assert client.get("/history/jobs/does-not-exist", headers=analyst_h).status_code == 404
