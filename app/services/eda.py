"""Automated Exploratory Data Analysis (EDA).

The EDA is computed entirely in pandas/numpy code - no AI involved. This is the
"human-verifiable" foundation that the LLM later summarizes. Any statistic the
LLM mentions can be traced back to this code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..models.schemas import (
    ColumnProfile,
    CorrelationInfo,
    EdaReport,
    OutlierInfo,
    QualityIssue,
)

ZSCORE_THRESHOLD = 2.5
IQR_MULTIPLIER = 1.5
OUTLIER_SAMPLE_CAP = 10_000
CORRELATION_CAP = 5_000


def to_py(value: Any) -> Any:
    """Recursively convert numpy types to native Python types for JSON."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return str(value)
    if value is pd.NA:
        return None
    if isinstance(value, dict):
        return {to_py(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _is_datelike(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    sample = series.dropna().head(20)
    if sample.empty or not pd.api.types.is_object_dtype(series):
        return False
    try:
        pd.to_datetime(sample, errors="raise")
        return True
    except Exception:
        return False


def _profile_column(name: str, series: pd.Series, n_top: int = 5) -> ColumnProfile:
    non_null = int(series.notna().sum())
    null_count = int(series.isna().sum())
    null_pct = round(null_count / len(series) * 100, 2) if len(series) else 0.0
    unique_count = int(series.nunique(dropna=True))

    numeric = pd.api.types.is_numeric_dtype(series) and not _is_datelike(series)
    datetime_col = _is_datelike(series)
    categorical = (
        not numeric
        and not datetime_col
        and (
            pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(series)
        )
    )

    stats: dict[str, Any] = {}
    top_values: list[dict[str, Any]] = []

    clean = series.dropna()

    if numeric and not clean.empty:
        num = pd.to_numeric(clean, errors="coerce").dropna()
        if not num.empty:
            stats = {
                "min": to_py(num.min()),
                "max": to_py(num.max()),
                "mean": round(float(num.mean()), 4),
                "median": round(float(num.median()), 4),
                "std": round(float(num.std(ddof=0)), 4),
                "q1": round(float(num.quantile(0.25)), 4),
                "q3": round(float(num.quantile(0.75)), 4),
                "skew": round(float(num.skew()), 4),
                "negative_count": int((num < 0).sum()),
                "zero_count": int((num == 0).sum()),
            }
    elif datetime_col and not clean.empty:
        dt = pd.to_datetime(clean, errors="coerce").dropna()
        if not dt.empty:
            stats = {
                "min": to_py(dt.min()),
                "max": to_py(dt.max()),
                "range_days": int((dt.max() - dt.min()).days),
            }

    if categorical or datetime_col:
        vc = series.dropna().value_counts().head(n_top)
        top_values = [{"value": to_py(k), "count": int(v)} for k, v in vc.items()]

    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        non_null=non_null,
        null_count=null_count,
        null_pct=null_pct,
        unique_count=unique_count,
        numeric=numeric,
        categorical=categorical,
        datetime=datetime_col,
        stats=stats,
        top_values=top_values,
    )


def _zscore_outliers(series: pd.Series) -> tuple[int, float, Any, Any] | None:
    num = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    if len(num) < 8:
        return None
    mean = float(num.mean())
    std = float(num.std(ddof=0))
    if std == 0 or np.isnan(std):
        return None
    if len(num) > OUTLIER_SAMPLE_CAP:
        sample = num.sample(OUTLIER_SAMPLE_CAP, random_state=42)
    else:
        sample = num
    z = (sample - mean) / std
    flags = sample[z.abs() > ZSCORE_THRESHOLD]
    if flags.empty:
        return None
    return int(flags.size), float(flags.size / len(num) * 100), to_py(flags.min()), to_py(flags.max())


def _iqr_outliers(series: pd.Series) -> tuple[int, float, Any, Any] | None:
    num = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    if len(num) < 8:
        return None
    q1 = float(num.quantile(0.25))
    q3 = float(num.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0:
        return None
    lo = q1 - IQR_MULTIPLIER * iqr
    hi = q3 + IQR_MULTIPLIER * iqr
    flags = num[(num < lo) | (num > hi)]
    if flags.empty:
        return None
    return int(flags.size), float(flags.size / len(num) * 100), to_py(flags.min()), to_py(flags.max())


def _correlations(df: pd.DataFrame) -> list[CorrelationInfo]:
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] < 2:
        return []
    mat = numeric.corr(numeric_only=True)
    pairs: list[tuple[str, str, float]] = []
    cols = mat.columns.tolist()
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            v = mat.loc[a, b]
            if np.isnan(v):
                continue
            pairs.append((a, b, float(v)))
    pairs.sort(key=lambda t: abs(t[2]), reverse=True)
    return [
        CorrelationInfo(pair=f"{a} vs {b}", correlation=round(v, 4))
        for a, b, v in pairs[:15]
    ]


def _quality_issues(df: pd.DataFrame) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    n = len(df)

    high_null = df.columns[df.isna().sum() / n > 0.3].tolist()
    if high_null:
        for c in high_null:
            pct = round(df[c].isna().sum() / n * 100, 1)
            issues.append(
                QualityIssue(
                    severity="high",
                    issue="High missing values",
                    details=f"Column '{c}' is missing {pct}% of its values.",
                )
            )

    low_null = df.columns[(df.isna().sum() / n > 0.05) & (df.isna().sum() / n <= 0.3)].tolist()
    for c in low_null:
        pct = round(df[c].isna().sum() / n * 100, 1)
        issues.append(
            QualityIssue(
                severity="medium",
                issue="Partial missing values",
                details=f"Column '{c}' is missing {pct}% of its values.",
            )
        )

    for c in df.select_dtypes(include=np.number):
        num = pd.to_numeric(df[c].dropna(), errors="coerce").dropna()
        if num.empty:
            continue
        neg = int((num < 0).sum())
        if neg > 0 and c.lower().split("_")[0] not in {"balance", "diff", "delta", "net", "profit", "change", "adjust"}:
            issues.append(
                QualityIssue(
                    severity="medium",
                    issue="Unexpected negative values",
                    details=f"Column '{c}' has {neg} negative values ({round(neg / len(df) * 100, 1)}%) - check whether they are legitimate.",
                )
            )
        if len(num) > 0:
            const_pct = float((num == num.iloc[0]).sum() / len(num) * 100)
            if const_pct > 99.0:
                issues.append(
                    QualityIssue(
                        severity="low",
                        issue="Constant column",
                        details=f"Column '{c}' has a single distinct value - it carries no signal for analysis.",
                    )
                )

    for c in df.columns:
        vc = df[c].dropna().value_counts()
        if len(vc) == len(df.dropna()):
            issues.append(
                QualityIssue(
                    severity="medium",
                    issue="High-cardinality column",
                    details=f"Column '{c}' is almost unique per row - unlikely to be useful as a grouping key.",
                )
            )

    dupes = int(df.duplicated().sum())
    if dupes > 0:
        issues.append(
            QualityIssue(
                severity="medium",
                issue="Duplicate rows",
                details=f"{dupes} fully duplicate rows found ({round(dupes / n * 100, 1)}%).",
            )
        )

    return issues[:20]


def compute_eda(df: pd.DataFrame, dataset_id: str, filename: str) -> EdaReport:
    columns = [_profile_column(c, df[c]) for c in df.columns]

    outliers: list[OutlierInfo] = []
    for c in df.select_dtypes(include=np.number):
        z = _zscore_outliers(df[c])
        if z:
            count, pct, lo, hi = z
            outliers.append(
                OutlierInfo(
                    column=c,
                    method="zscore",
                    threshold=ZSCORE_THRESHOLD,
                    count=count,
                    pct=round(pct, 2),
                    min_val=lo,
                    max_val=hi,
                )
            )
        else:
            iq = _iqr_outliers(df[c])
            if iq:
                count, pct, lo, hi = iq
                outliers.append(
                    OutlierInfo(
                        column=c,
                        method="iqr",
                        threshold=IQR_MULTIPLIER,
                        count=count,
                        pct=round(pct, 2),
                        min_val=lo,
                        max_val=hi,
                    )
                )

    missing_total = int(df.isna().sum().sum())
    missing_pct = round(missing_total / (len(df) * len(df.columns)) * 100, 2) if len(df) and len(df.columns) else 0.0

    return EdaReport(
        dataset_id=dataset_id,
        filename=filename,
        rows=len(df),
        columns=len(df.columns),
        memory_bytes=int(df.memory_usage(deep=True).sum()),
        missing_total=missing_total,
        missing_pct=missing_pct,
        duplicate_rows=int(df.duplicated().sum()),
        column_profiles=columns,
        correlations=_correlations(df),
        outliers=outliers,
        quality_issues=_quality_issues(df),
    )
