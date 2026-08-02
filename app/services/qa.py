"""Question-answering engine: natural language -> SQL -> result.

Two layers:
1. LLM layer: translates the question into SQLite SQL (with a read-only
   authorizer so only SELECT is ever allowed), executes it, and turns the
   result into plain English.
2. Rule-based fallback: answers common questions (counts, filters,
   max/min/avg, previews) with pandas so the app still works without a key.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Optional

import pandas as pd

from ..models.schemas import AskResponse
from ..prompts.templates import QA_RULES_V1, QA_SQL_V1
from .llm import get_llm_client

FORBIDDEN_SQL = re.compile(
    r"\b(DROP|INSERT|UPDATE|DELETE|CREATE|ALTER|ATTACH|DETACH|PRAGMA|VACUUM|"
    r"REINDEX|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|TRIGGER)\b",
    re.IGNORECASE,
)

RESULT_CAP = 20


class ReadOnlyBlocker:
    """Rejects any SQLite action that is not a read."""

    _ALLOWED = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }

    def __call__(self, action, arg1, arg2, dbname, source):
        if action in self._ALLOWED:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY


def _build_db(df: pd.DataFrame) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    cols = list(df.columns)
    col_defs = ", ".join(f'"{c}"' for c in cols)
    conn.execute(f'CREATE TABLE "data" ({col_defs})')

    placeholders = ", ".join("?" for _ in cols)
    insert_sql = f'INSERT INTO "data" VALUES ({placeholders})'

    clean = df.replace({float("nan"): None, float("inf"): None, float("-inf"): None})
    tuples = [tuple(None if pd.isna(v) else v for v in row) for row in clean.itertuples(index=False)]
    conn.executemany(insert_sql, tuples)
    conn.commit()
    conn.set_authorizer(ReadOnlyBlocker())
    conn.row_factory = sqlite3.Row
    return conn


def _schema_text(df: pd.DataFrame) -> str:
    lines = []
    for c in df.columns:
        series = df[c]
        dtype = str(series.dtype)
        example = series.dropna().iloc[0] if series.notna().any() else None
        lines.append(f'- "{c}" ({dtype}) e.g. {example}')
    return "\n".join(lines)


def _sample_rows(df: pd.DataFrame, n: int = 3) -> str:
    return df.head(n).to_string(index=False)


def _sanitize_sql(sql: str) -> Optional[str]:
    sql = sql.strip().rstrip(";").strip()
    if not sql.lower().startswith("select"):
        return None
    if FORBIDDEN_SQL.search(sql):
        return None
    if not re.search(r"\blimit\b", sql, re.IGNORECASE):
        sql = f"{sql} LIMIT {RESULT_CAP}"
    return sql


def _rows_to_text(rows: list[sqlite3.Row]) -> str:
    if not rows:
        return "The query returned no rows."
    headers = rows[0].keys()
    widths = {h: max(len(h), max((len(str(r[h])) for r in rows), default=0)) for h in headers}
    lines = [" | ".join(h.ljust(widths[h]) for h in headers)]
    lines.append("-+-".join("-" * widths[h] for h in headers))
    for r in rows:
        lines.append(" | ".join(str(r[h]).ljust(widths[h]) for h in headers))
    return "\n".join(lines)


def _rows_to_data(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [{k: r[k] for k in r.keys()} for r in rows]


def _llm_answer_english(question: str, sql: str, rows_text: str) -> Optional[str]:
    client = get_llm_client()
    if not client.available:
        return None
    prompt = QA_RULES_V1.format(question=question, sql=sql, result=rows_text)
    return client.generate(prompt, temperature=0.2)


# ------------------------------------------------------------- LLM path

def _answer_with_llm(df: pd.DataFrame, question: str) -> AskResponse:
    client = get_llm_client()
    schema = _schema_text(df)
    sample = _sample_rows(df)
    prompt = QA_SQL_V1.format(
        columns_with_types=schema,
        sample_rows=sample,
        question=question,
    )
    sql = client.generate(prompt, temperature=0.0)
    if not sql:
        raise ValueError("LLM did not return a query")

    sql = _sanitize_sql(sql)
    if not sql:
        raise ValueError("LLM produced a disallowed query")

    conn = _build_db(df)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchall()
    except Exception as exc:
        raise ValueError(f"SQL execution failed: {exc}") from exc
    finally:
        conn.close()

    data = _rows_to_data(rows)
    rows_text = _rows_to_text(rows)
    english = _llm_answer_english(question, sql, rows_text)
    answer = english if english else rows_text
    return AskResponse(
        dataset_id="",
        question=question,
        answer=answer,
        sql=sql,
        data=data[:RESULT_CAP],
        source="llm",
    )


# ------------------------------------------------------------- fallback

def _fuzzy_column(df: pd.DataFrame, token: str) -> Optional[str]:
    token = token.lower().strip()
    for c in df.columns:
        if c.lower() == token:
            return c
    for c in df.columns:
        if token in c.lower() or c.lower() in token:
            return c
    return None


def _answer_fallback(df: pd.DataFrame, question: str) -> AskResponse:
    q = question.lower()
    n = len(df)

    m = re.search(r"(?:where|where is|with|are|have|having|for)\s+(?:all\s+)?([a-z][a-z_ ]*?)\s+(?:is|=|equals?|are)\s+[\"']?([^\"' ]+)[\"']?", q)
    if m:
        col = _fuzzy_column(df, m.group(1))
        value = m.group(2).strip(".,;!?")
        if col is None:
            return AskResponse(
                dataset_id="",
                question=question,
                answer=f"I couldn't find a column matching '{m.group(1)}'. Available columns: {', '.join(df.columns)}.",
                source="fallback",
            )
        mask = df[col].astype(str).str.lower() == value.lower()
        count = int(mask.sum())
        return AskResponse(
            dataset_id="",
            question=question,
            answer=f"{count:,} rows match '{col} = {value}'.",
            data=df[mask].head(10).replace({float("nan"): None}).to_dict(orient="records"),
            source="fallback",
        )

    if any(pat in q for pat in ["how many rows", "how many records", "row count", "number of rows", "number of records", "how many entries"]):
        return AskResponse(
            dataset_id="",
            question=question,
            answer=f"The dataset has {n:,} rows and {len(df.columns)} columns.",
            source="fallback",
        )

    m = re.search(r"(?:show|display|preview|first|see).*?(?:first\s+)?(\d+)?\s*rows?|^preview", q)
    if m and "sample" not in q:
        limit = int(m.group(1)) if m.group(1) else 5
        limit = min(max(limit, 1), 20)
        preview = df.head(limit).to_string(index=False)
        return AskResponse(
            dataset_id="",
            question=question,
            answer=preview,
            data=df.head(limit).replace({float("nan"): None}).to_dict(orient="records"),
            source="fallback",
        )

    agg = next((a for a in ["max", "min", "mean", "average", "avg", "sum", "count of distinct", "unique"] if a in q), None)
    agg_col = None
    if agg:
        for c in df.columns:
            if c.lower() in q:
                agg_col = c
                break
        if agg_col is not None:
            series = pd.to_numeric(df[agg_col], errors="coerce").dropna()
            if agg in ("max", "min", "mean", "average", "avg", "sum") and series.empty:
                return AskResponse(
                    dataset_id="",
                    question=question,
                    answer=f"Column '{agg_col}' is not numeric, so I cannot compute {agg}.",
                    source="fallback",
                )
            if agg == "max":
                val = series.max() if not series.empty else None
                return AskResponse(dataset_id="", question=question, answer=f"Maximum of '{agg_col}' is {val}.", source="fallback")
            if agg == "min":
                val = series.min() if not series.empty else None
                return AskResponse(dataset_id="", question=question, answer=f"Minimum of '{agg_col}' is {val}.", source="fallback")
            if agg in ("mean", "average", "avg"):
                val = series.mean() if not series.empty else None
                return AskResponse(dataset_id="", question=question, answer=f"Average of '{agg_col}' is {round(float(val), 4)}.", source="fallback")
            if agg == "sum":
                val = series.sum() if not series.empty else None
                return AskResponse(dataset_id="", question=question, answer=f"Sum of '{agg_col}' is {val}.", source="fallback")
            if agg in ("count of distinct", "unique"):
                val = df[agg_col].nunique()
                return AskResponse(dataset_id="", question=question, answer=f"'{agg_col}' has {val} distinct values.", source="fallback")

    return AskResponse(
        dataset_id="",
        question=question,
        answer=(
            "I couldn't confidently parse that question without the LLM configured. "
            "Try asking things like: 'How many rows are there?', "
            "'What is the average of <column>?', "
            "'How many rows have <column> = value?', or 'Preview the first 5 rows'. "
            f"Available columns: {', '.join(df.columns)}."
        ),
        source="fallback",
    )


# ------------------------------------------------------------- entry point

def ask(df: pd.DataFrame, question: str, dataset_id: str) -> AskResponse:
    client = get_llm_client()
    if client.available:
        try:
            resp = _answer_with_llm(df, question)
            resp.dataset_id = dataset_id
            return resp
        except Exception:
            pass
    resp = _answer_fallback(df, question)
    resp.dataset_id = dataset_id
    return resp
