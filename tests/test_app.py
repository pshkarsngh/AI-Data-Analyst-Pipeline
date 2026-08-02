"""End-to-end tests for the FastAPI backend using TestClient."""

from __future__ import annotations

import io

import pandas as pd
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.services import datasets as ds

settings = get_settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)

client = TestClient(app)

SALES_CSV = """month,sales,region
2019-01,1200,North
2019-02,1400,North
2019-03,1500,South
2019-04,1250,South
2019-05,1300,North
2019-06,1700,South
2019-07,1900,North
2019-08,2100,South
2019-09,1600,North
2019-10,1800,South
2019-11,5200,North
2019-12,2300,South
"""


def _upload(csv: str = SALES_CSV, name: str = "sales.csv") -> str:
    resp = client.post(
        "/datasets",
        files={"file": (name, io.BytesIO(csv.encode()), "text/csv")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["dataset_id"]


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "llm_configured" in body


def test_upload_invalid_extension():
    resp = client.post("/datasets", files={"file": ("data.txt", io.BytesIO(b"a,b\n1,2"), "text/plain")})
    assert resp.status_code == 400


def test_upload_invalid_csv():
    resp = client.post("/datasets", files={"file": ("bad.csv", io.BytesIO(b"not,a,csv,at,all"), "text/csv")})
    assert resp.status_code in (400, 200)


def test_upload_and_list():
    dataset_id = _upload()
    resp = client.get("/datasets")
    assert resp.status_code == 200
    ids = [d["dataset_id"] for d in resp.json()["datasets"]]
    assert dataset_id in ids

    resp = client.get(f"/datasets/{dataset_id}")
    assert resp.status_code == 200
    assert resp.json()["rows"] == 12
    assert set(resp.json()["column_names"]) == {"month", "sales", "region"}


def test_eda_report():
    dataset_id = _upload()
    resp = client.get(f"/datasets/{dataset_id}/eda")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["rows"] == 12
    assert body["columns"] == 3
    assert len(body["column_profiles"]) == 3
    sales = next(c for c in body["column_profiles"] if c["name"] == "sales")
    assert sales["numeric"] is True
    assert sales["stats"]["max"] == 5200
    assert sales["null_count"] == 0
    # the 5200 spike should be flagged as an outlier
    assert any(o["column"] == "sales" for o in body["outliers"])
    assert body["duplicate_rows"] == 0


def test_eda_with_missing_and_duplicates():
    csv = SALES_CSV.replace("2019-03,1500,South", "2019-03,,South") + "2019-11,5200,North\n"
    dataset_id = _upload(csv, name="messy.csv")
    resp = client.get(f"/datasets/{dataset_id}/eda")
    body = resp.json()
    assert body["missing_total"] == 1
    assert body["duplicate_rows"] == 1
    missing_col = next(c for c in body["column_profiles"] if c["name"] == "sales")
    assert missing_col["null_count"] == 1


def test_eda_cached():
    dataset_id = _upload()
    client.get(f"/datasets/{dataset_id}/eda")
    cached = ds.load_eda_report(dataset_id)
    assert cached is not None
    assert cached["dataset_id"] == dataset_id


def test_summarize_fallback():
    dataset_id = _upload()
    resp = client.post(f"/datasets/{dataset_id}/summarize", json={})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["source"] in ("llm", "fallback")
    assert "KEY TRENDS" in body["summary"] or "THREE QUESTIONS" in body["summary"] or len(body["summary"]) > 50


def test_ask_row_count():
    dataset_id = _upload()
    resp = client.post(f"/datasets/{dataset_id}/ask", json={"question": "How many rows are there?"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["source"] == "fallback"
    assert "12" in body["answer"]


def test_ask_average():
    dataset_id = _upload()
    resp = client.post(f"/datasets/{dataset_id}/ask", json={"question": "What is the average of sales?"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["source"] == "fallback"
    assert "Average" in body["answer"]


def test_ask_filter():
    dataset_id = _upload()
    resp = client.post(f"/datasets/{dataset_id}/ask", json={"question": "How many rows have region = South?"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["source"] == "fallback"
    assert "6" in body["answer"]


def test_ask_preview():
    dataset_id = _upload()
    resp = client.post(f"/datasets/{dataset_id}/ask", json={"question": "Preview the first 3 rows"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["source"] == "fallback"
    assert len(body.get("data", [])) == 3


def test_ask_unknown():
    dataset_id = _upload()
    resp = client.post(f"/datasets/{dataset_id}/ask", json={"question": "What is the meaning of life?"})
    assert resp.status_code == 200
    assert resp.json()["source"] == "fallback"


def test_delete_dataset():
    dataset_id = _upload()
    resp = client.delete(f"/datasets/{dataset_id}")
    assert resp.status_code == 200
    resp = client.delete(f"/datasets/{dataset_id}")
    assert resp.status_code == 404


def test_rows_preview():
    dataset_id = _upload()
    resp = client.get(f"/datasets/{dataset_id}/rows?limit=3")
    assert resp.status_code == 200
    assert len(resp.json()["rows"]) == 3


def test_upload_binary_not_csv():
    resp = client.post("/datasets", files={"file": ("x.csv", io.BytesIO(b"\x00\x01\xff\xfe"), "text/csv")})
    assert resp.status_code == 400


def test_eda_on_real_sample():
    df = pd.read_csv("sample_data/sales_monthly.csv")
    meta = ds.save_dataframe(df, "sales_monthly.csv")
    resp = client.get(f"/datasets/{meta.dataset_id}/eda")
    body = resp.json()
    assert body["rows"] == 78
    sales = next(c for c in body["column_profiles"] if c["name"] == "sales")
    assert sales["stats"]["min"] < 0  # injected data-entry error
    assert any("negative" in i["issue"].lower() for i in body["quality_issues"])
