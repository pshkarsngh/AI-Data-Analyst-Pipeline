"""Versioned prompt templates.

Prompts are kept here so every prompt used is saved, versioned, and auditable
(methodology over magic). Each template has a version tag and documents what
changes between versions in the README.
"""

# ---------------------------------------------------------------- summaries

SUMMARY_V1 = """\
You are a senior data analyst. Below is the output of an automated Exploratory \
Data Analysis (EDA) performed on a dataset. The statistics were computed by \
code (pandas) and are accurate - do not invent numbers.

Your job: write a plain-English executive summary for a non-technical business \
audience. Focus on:
1. KEY TRENDS - what stands out in the data (highest/lowest values, strong \
correlations, notable distributions).
2. DATA-QUALITY PROBLEMS - missing values, outliers, duplicates, suspicious \
values, and what each implies for analysis.
3. THREE QUESTIONS - 3 concrete business questions this dataset could answer, \
each phrased as a question a stakeholder would ask.

Be concise but specific. Refer to actual column names and numbers from the EDA. \
Use plain language, no jargon. Format the answer with the three section \
headings given above.

=== EDA REPORT START ===
{eda_json}
=== EDA REPORT END ===
"""

# ---------------------------------------------------------------- QA / SQL

QA_SQL_V1 = """\
You translate natural-language questions about a dataset into SQLite SQL queries.

Rules:
- Only output the raw SQL. No markdown, no explanation, no comments.
- Table name is always: `data`
- Only SELECT queries are allowed. Never use UPDATE, DELETE, INSERT, DROP, \
CREATE, ALTER, ATTACH, PRAGMA, or any pragma/hidden queries.
- Always add LIMIT 20 unless the question explicitly asks for all rows.
- Use the column names exactly as listed. Use double quotes around column \
names that contain special characters or spaces, and double quotes for \
string literals if needed (standard SQLite).
- If the question is ambiguous, choose the most reasonable interpretation.

=== SCHEMA ===
{columns_with_types}

=== SAMPLE ROWS ===
{sample_rows}

=== QUESTION ===
{question}
"""

QA_RULES_V1 = """\
Answer the question about the dataset using ONLY the SQL result below.

=== QUESTION ===
{question}

=== SQL USED ===
{sql}

=== RESULT ===
{result}

=== RULES ===
- Answer in 1-3 clear sentences in plain English for a business audience.
- Reference the actual numbers from the result. Do not invent numbers.
- If the result is empty, say so and suggest why.
"""
