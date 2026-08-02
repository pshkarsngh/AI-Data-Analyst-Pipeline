# AI Data-Analyst Pipeline — "Ask Your CSV"

Backend for Project 4 of the Google Data Analytics Apprenticeship portfolio:
upload a CSV and get (1) an automated EDA report, (2) an LLM-generated
plain-English summary, and (3) a natural-language Q&A loop.

**Core principle:** all statistics are computed by pandas code (human-verifiable).
The LLM (Gemini) only *summarizes* numbers it is given or translates questions
into SQL — it never produces statistics on its own.

## Architecture

```
app/
  main.py                 FastAPI app + routes
  config.py               settings (.env overrides)
  models/schemas.py       pydantic request/response models
  services/
    datasets.py           CSV persistence + metadata
    eda.py                EDA computation (stats, missing, correlations, outliers)
    llm.py                graceful Gemini client wrapper
    summarize.py          LLM plain-English summary + deterministic fallback
    qa.py                 question -> SQL -> result (read-only SQLite) + rule fallback
  prompts/templates.py    versioned prompt templates (V1)
sample_data/              ready-to-try CSVs (sales, reviews, customers)
data/                     uploaded dataset snapshots (gitignored)
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | App + LLM status |
| POST | `/datasets` | Upload a CSV |
| GET | `/datasets` | List datasets |
| GET | `/datasets/{id}` | Dataset metadata |
| DELETE | `/datasets/{id}` | Delete a dataset |
| GET | `/datasets/{id}/eda` | Automated EDA report (computed by pandas) |
| POST | `/datasets/{id}/summarize` | LLM plain-English summary |
| POST | `/datasets/{id}/ask` | `{question: "..."}` natural-language Q&A |
| GET | `/datasets/{id}/rows?limit=10` | Row preview |

Interactive docs: `http://localhost:8000/docs` (FastAPI/OpenAPI).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# optional: enable Gemini (get a free key at https://aistudio.google.com/apikey)
copy .env.example .env          # then set GEMINI_API_KEY=...

uvicorn app.main:app --reload
```

Without a key the app runs fully — EDA works, summaries use a deterministic
fallback, and simple Q&A ("how many rows", "average of column", "how many rows
have column = value", preview) is answered by rules. With a key, the LLM writes
richer summaries and answers arbitrary questions via SQL.

## Sample datasets

- `sample_data/sales_monthly.csv` — 78 months of sales with an injected spike,
  dips, a data-entry error (negative value), and a missing month.
- `sample_data/customer_reviews.csv` — 600 product reviews with category, rating,
  text, and date.
- `sample_data/customers_rfm.csv` — 800 customers with order frequency and spend
  (ready for RFM-style segmentation).

## Try it end-to-end

```powershell
# start the server (above), then in a second shell:
$curl = "$env:ProgramFiles\Git\mingw64\bin\curl.exe"   # if curl not on PATH

# upload a sample
$resp = curl -s -X POST -F "file=@sample_data/sales_monthly.csv" http://localhost:8000/datasets
$id = ($resp | ConvertFrom-Json).dataset_id
$id

# EDA report
curl -s http://localhost:8000/datasets/$id/eda

# LLM summary (requires GEMINI_API_KEY, else deterministic fallback)
curl -s -X POST http://localhost:8000/datasets/$id/summarize

# ask a question
curl -s -X POST http://localhost:8000/datasets/$id/ask -H "Content-Type: application/json" -d '{\"question\": \"How many rows are there?\"}'
curl -s -X POST http://localhost:8000/datasets/$id/ask -H "Content-Type: application/json" -d '{\"question\": \"What was the average sales per month?\"}'
```

## Tests

```bash
pip install pytest
python -m pytest -q
```

## Design notes (for the interview)

- **Baseline-first:** EDA is pure pandas — the anomaly detection (z-score / IQR),
  missing-value stats, and correlations can all be explained without AI.
- **Human-verified:** the LLM only consumes numbers produced by `services/eda.py`.
  In the portfolio's Audit doc, log every prompt + output + correction.
- **Guardrails:** the Q&A layer runs SQL in a SQLite connection whose
  `set_authorizer` blocks every non-read action, so generated SQL can never
  mutate data. A `FORBIDDEN_SQL` filter and forced `LIMIT` back that up.
- **Graceful degradation:** no API key => deterministic fallbacks, so the demo
  never dies at a meeting.
- **Methodology over magic:** every prompt lives in `app/prompts/templates.py`
  with a version tag.

## Roadmap

- Frontend (Streamlit or FastAPI-served web UI) — upload, dashboard, chat.
- Streaming LLM responses; prompt versioning UI.
- Cached EDA reports keyed by file hash to avoid recompute on re-upload.
