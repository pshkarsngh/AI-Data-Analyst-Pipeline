"""Dataset persistence and loading.

Uploaded CSVs are stored on disk under the configured data directory and
loaded on demand as pandas DataFrames.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import get_settings
from ..models.schemas import DatasetMeta

_snapshot_dir_name = ".snapshots"


def _safe_id() -> str:
    return uuid.uuid4().hex[:16]


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def _clean_column(name: Any) -> str:
    s = str(name).strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    return s or "unnamed"


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={c: _clean_column(c) for c in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def save_dataframe(df: pd.DataFrame, filename: str) -> DatasetMeta:
    """Persist a DataFrame as a CSV snapshot and return its metadata."""
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    snapshots = settings.data_dir / _snapshot_dir_name
    snapshots.mkdir(parents=True, exist_ok=True)

    dataset_id = _safe_id()
    dest = snapshots / f"{dataset_id}.csv"
    df.to_csv(dest, index=False)

    size_kb = round(dest.stat().st_size / 1024, 2)
    return DatasetMeta(
        dataset_id=dataset_id,
        filename=filename,
        rows=len(df),
        columns=len(df.columns),
        size_kb=size_kb,
        column_names=list(df.columns),
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def snapshot_path(dataset_id: str) -> Path:
    settings = get_settings()
    return settings.data_dir / _snapshot_dir_name / f"{dataset_id}.csv"


def load_dataframe(dataset_id: str) -> pd.DataFrame:
    """Load a stored dataset as a normalized pandas DataFrame."""
    path = snapshot_path(dataset_id)
    if not path.exists():
        raise FileNotFoundError(f"Dataset '{dataset_id}' not found")
    df = pd.read_csv(path)
    return _normalize_columns(df)


def list_datasets() -> list[DatasetMeta]:
    settings = get_settings()
    snapshots = settings.data_dir / _snapshot_dir_name
    if not snapshots.exists():
        return []
    metas: list[DatasetMeta] = []
    for csv in sorted(snapshots.glob("*.csv")):
        try:
            df = pd.read_csv(csv, nrows=1)
            meta_path = csv.with_suffix(".meta.json")
            if meta_path.exists():
                metas.append(DatasetMeta.model_validate_json(meta_path.read_text(encoding="utf-8")))
                continue
            metas.append(
                DatasetMeta(
                    dataset_id=csv.stem,
                    filename=csv.name,
                    rows=0,
                    columns=len(df.columns),
                    size_kb=round(csv.stat().st_size / 1024, 2),
                    column_names=list(df.columns),
                    created_at="unknown",
                )
            )
        except Exception:
            continue
    return metas


def get_metadata(dataset_id: str) -> DatasetMeta:
    for meta in list_datasets():
        if meta.dataset_id == dataset_id:
            return meta
    raise FileNotFoundError(f"Dataset '{dataset_id}' not found")


def write_metadata(meta: DatasetMeta) -> None:
    path = snapshot_path(meta.dataset_id).with_suffix(".meta.json")
    path.write_text(meta.model_dump_json(), encoding="utf-8")


def delete_dataset(dataset_id: str) -> bool:
    path = snapshot_path(dataset_id)
    meta_path = path.with_suffix(".meta.json")
    removed = False
    for p in (path, meta_path):
        if p.exists():
            p.unlink()
            removed = True
    return removed


def save_eda_report(dataset_id: str, report: dict[str, Any]) -> None:
    settings = get_settings()
    reports = settings.data_dir / ".reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"{dataset_id}.json").write_text(
        json.dumps(report, default=str), encoding="utf-8"
    )


def load_eda_report(dataset_id: str) -> dict[str, Any] | None:
    settings = get_settings()
    path = settings.data_dir / ".reports" / f"{dataset_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
