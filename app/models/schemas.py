"""Pydantic request/response schemas."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class DatasetMeta(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: int
    size_kb: float
    column_names: list[str]
    created_at: str


class DatasetList(BaseModel):
    datasets: list[DatasetMeta]


class UploadResponse(BaseModel):
    dataset_id: str
    message: str
    metadata: DatasetMeta


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    non_null: int
    null_count: int
    null_pct: float
    unique_count: int
    numeric: bool
    categorical: bool
    datetime: bool
    stats: dict[str, Any] = Field(default_factory=dict)
    top_values: list[dict[str, Any]] = Field(default_factory=list)


class OutlierInfo(BaseModel):
    column: str
    method: Literal["zscore", "iqr"]
    threshold: float
    count: int
    pct: float
    min_val: Any
    max_val: Any


class CorrelationInfo(BaseModel):
    pair: str
    correlation: float


class QualityIssue(BaseModel):
    severity: Literal["high", "medium", "low"]
    issue: str
    details: str


class EdaReport(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: int
    memory_bytes: int
    missing_total: int
    missing_pct: float
    duplicate_rows: int
    column_profiles: list[ColumnProfile]
    correlations: list[CorrelationInfo]
    outliers: list[OutlierInfo]
    quality_issues: list[QualityIssue]


class SummarizeRequest(BaseModel):
    focus: str = "general"


class SummarizeResponse(BaseModel):
    dataset_id: str
    summary: str
    source: Literal["llm", "fallback"]
    model: Optional[str] = None
    llm_available: bool


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class AskResponse(BaseModel):
    dataset_id: str
    question: str
    answer: str
    sql: Optional[str] = None
    data: Optional[list[dict[str, Any]]] = None
    source: Literal["llm", "fallback", "error"]


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    llm_enabled: bool
    llm_configured: bool
    model: Optional[str] = None
