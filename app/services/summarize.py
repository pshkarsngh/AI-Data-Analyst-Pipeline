"""LLM-generated plain-English summaries of the EDA report.

The EDA is computed by code; the LLM only translates those numbers into a
business-friendly summary. If the LLM is unavailable, a deterministic fallback
summary is produced from the same numbers.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..models.schemas import EdaReport
from ..prompts.templates import SUMMARY_V1
from .llm import get_llm_client


def _fallback_summary(report: EdaReport) -> str:
    lines: list[str] = []
    lines.append(f"SUMMARY (fallback - no LLM configured)")
    lines.append("")
    lines.append(f"KEY TRENDS: This dataset has {report.rows:,} rows and {report.columns} columns.")
    num_cols = [c for c in report.column_profiles if c.numeric]
    if num_cols:
        desc = ", ".join(f"{c.name} (mean {c.stats.get('mean')})" for c in num_cols[:5])
        lines.append(f"- Numeric columns include: {desc}.")
    if report.correlations:
        top = report.correlations[0]
        lines.append(f"- Strongest correlation: {top.pair} = {top.correlation}.")
    lines.append("")
    lines.append("DATA-QUALITY PROBLEMS:")
    if report.quality_issues:
        for issue in report.quality_issues[:5]:
            lines.append(f"- [{issue.severity.upper()}] {issue.issue}: {issue.details}")
    else:
        lines.append("- No obvious quality problems detected.")
    if report.outliers:
        lines.append("")
        lines.append("OUTLIERS:")
        for o in report.outliers[:5]:
            lines.append(f"- {o.column}: {o.count} outliers ({o.pct}%) via {o.method}.")
    lines.append("")
    lines.append("THREE QUESTIONS THIS DATA COULD ANSWER:")
    lines.append("1. Which segments or categories drive most of the value in this data?")
    lines.append("2. Are the identified outliers real events or data-entry errors?")
    lines.append("3. Which columns best predict the key business outcome?")
    return "\n".join(lines)


def summarize_eda(report: EdaReport) -> tuple[str, str, Optional[str]]:
    """Return (summary_text, source, model_used). source is 'llm' or 'fallback'."""
    client = get_llm_client()
    if not client.available:
        return _fallback_summary(report), "fallback", None

    payload = report.model_dump(mode="json")
    prompt = SUMMARY_V1.format(eda_json=json.dumps(payload, indent=2))
    text = client.generate(prompt, temperature=0.3)
    if text:
        return text, "llm", client.model
    return _fallback_summary(report), "fallback", client.model
