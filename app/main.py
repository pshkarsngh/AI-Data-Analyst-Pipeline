"""FastAPI application for the AI Data-Analyst Pipeline backend."""

from __future__ import annotations

import io
from typing import Annotated, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .models.schemas import (
    AskRequest,
    AskResponse,
    DatasetList,
    DatasetMeta,
    EdaReport,
    HealthResponse,
    SummarizeRequest,
    SummarizeResponse,
    UploadResponse,
)
from .services import datasets as ds
from .services import eda as eda_svc
from .services import qa as qa_svc
from .services import summarize as summarize_svc
from .services.llm import get_llm_client

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Upload a CSV, get an automated EDA report, an LLM-generated plain-English "
        "summary, and a natural-language Q&A loop."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    llm = get_llm_client()
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        llm_enabled=settings.llm_enabled,
        llm_configured=settings.gemini_configured,
        model=llm.model if llm.available else None,
    )


@app.post("/datasets", response_model=UploadResponse)
async def upload_dataset(file: Annotated[UploadFile, File(...)]) -> UploadResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
        )

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV has no data rows.")

    if len(df) > settings.max_rows:
        raise HTTPException(
            status_code=413,
            detail=f"CSV exceeds the {settings.max_rows:,} row limit.",
        )

    meta = ds.save_dataframe(df, file.filename)
    ds.write_metadata(meta)
    return UploadResponse(
        dataset_id=meta.dataset_id,
        message="Dataset uploaded and stored.",
        metadata=meta,
    )


@app.get("/datasets", response_model=DatasetList)
def list_datasets() -> DatasetList:
    return DatasetList(datasets=ds.list_datasets())


@app.get("/datasets/{dataset_id}", response_model=DatasetMeta)
def get_dataset(dataset_id: str) -> DatasetMeta:
    try:
        return ds.get_metadata(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, object]:
    if not ds.delete_dataset(dataset_id):
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
    return {"deleted": True, "dataset_id": dataset_id}


@app.get("/datasets/{dataset_id}/eda", response_model=EdaReport)
def get_eda(dataset_id: str) -> EdaReport:
    cached = ds.load_eda_report(dataset_id)
    if cached:
        return EdaReport.model_validate(cached)
    try:
        df = ds.load_dataframe(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    meta = ds.get_metadata(dataset_id)
    report = eda_svc.compute_eda(df, dataset_id, meta.filename)
    ds.save_eda_report(dataset_id, report.model_dump(mode="json"))
    return report


@app.post("/datasets/{dataset_id}/summarize", response_model=SummarizeResponse)
def summarize_dataset(dataset_id: str, req: Optional[SummarizeRequest] = None) -> SummarizeResponse:
    try:
        df = ds.load_dataframe(dataset_id)
        meta = ds.get_metadata(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    report = eda_svc.compute_eda(df, dataset_id, meta.filename)
    text, source, model = summarize_svc.summarize_eda(report)
    return SummarizeResponse(
        dataset_id=dataset_id,
        summary=text,
        source=source,
        model=model,
        llm_available=get_llm_client().available,
    )


@app.post("/datasets/{dataset_id}/ask", response_model=AskResponse)
def ask_dataset(dataset_id: str, req: AskRequest) -> AskResponse:
    try:
        df = ds.load_dataframe(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return qa_svc.ask(df, req.question, dataset_id)


@app.get("/datasets/{dataset_id}/rows")
def preview_rows(dataset_id: str, limit: int = 10) -> dict[str, object]:
    try:
        df = ds.load_dataframe(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    limit = max(1, min(int(limit), 200))
    preview = df.head(limit).replace({float("nan"): None})
    return {"dataset_id": dataset_id, "rows": preview.to_dict(orient="records")}
