# The Data Janitor

> **Clean and review CSV and Excel files in one workspace.**

You can run The Data Janitor entirely on your machine or let an AI provider suggest a cleaning plan. If no provider is available, the local planner takes over. Both paths use the same safety checks.

## Live Demo

- [**Live App (Vercel)**](https://the-data-janitor.vercel.app/)
- [**Backend API (Render)**](https://the-data-janitor.onrender.com/api/health) — check the API status
- [**GitHub Repo**](https://github.com/AyushVishwakarma19/The-Data-Janitor)

> *The free Render backend sleeps after about 15 minutes of inactivity. The first request after that may take 30–50 seconds to wake it up. Each browser automatically gets its own isolated History through an anonymous `X-Client-ID` stored in `localStorage`.*

---

## Why I Built This (The Problem)

Inconsistent dates, duplicate rows, typos, and missing values make manual cleanup slow and error-prone.
One-off scripts can break when formats change, and black-box AI can silently overwrite values without showing which ones it estimated.

I built **The Data Janitor** to run deterministic Python rules on a copy, preserve the original, and leave outliers untouched for human review. You can inspect `Modified`, `Estimated`, and `Flagged` cells in the grid.
Export the result as CSV, XLSX, Parquet, or JSON. Reuse **Cleaning Rules** on the next file and audit this run with a **Proof Report**.

---

## 🛡️ Core Philosophy: Deterministic-First & Zero Silent Data Loss

> **Safety comes first: automation fixes structure, never silently overwrites truth.**

- **Preserve the original.** Cleaning and manual edits affect a separate working copy.
- **Check every plan.** The five safety tiers are `SAFE_AUTOMATIC`, `STATISTICAL_CORRECTION`, `CONTEXT_DEPENDENT`, `DESTRUCTIVE`, and `FLAG_ONLY`.
- **Trace each changed cell.** `Modified` shows a change to an existing value. `Estimated` identifies a filled gap and the method used.
- **Keep people in control.** Routine fixes can remove empty rows and exact duplicates. The safety gate holds targeted row deletion and outlier capping for human review.

---

## 🎯 Key Cleaning Capabilities

The engine profiles each selected table, checks the proposed changes, then validates the cleaned result with Pandera.

1. **Smart Ingestion & Multi-Sheet XLSX**

   Detect CSV encoding and delimiters, locate headers and summary footers, and clean selected worksheets while preserving cover sheets. Defaults are **100 MB per file** and **500,000 rows per CSV or selected sheet**.

2. **Two-Pass Planning & Automatic Failover**

   By default, the planner tries Groq, Gemini, then OpenRouter, skipping providers without keys. If none are available or all fail, `LocalDeterministicEngine` takes over. A second pass runs only when issues remain, such as duplicates exposed by normalization.

3. **Smart Type & Value Recovery**

   Recognize `True.` and `False.` as booleans. The `cross_column_rule` method can recover a missing flag when a positive count predicts `True` in at least 99% of observed cases. Numeric estimates using `linear_relation` require `|r| >= 0.99` and at least 30 observed pairs.

4. **Lossy-Cast Protection & Semantic Preservation**

   The engine protects ID columns and blocks numeric or date conversions by default if `>5%` of observed values fail to parse. Text and category columns can retain `"None"` as a meaningful label when separate markers such as `N/A` indicate missing values.

5. **25 Registered Operations**

   Only approved Python handlers can execute. The audit log records applied, flagged, and skipped operations, including unknown operation names.

<details>
<summary>View all 25 registered operations</summary>

The table groups the [registered handlers](backend/app/operations.py) by task.

| Purpose | `OPERATION_REGISTRY` keys |
| --- | --- |
| Clean text and nulls | `standardize_missing_tokens`, `trim_whitespace`, `normalize_case` |
| Clean table structure | `drop_empty_rows`, `drop_empty_columns`, `drop_unnamed_index_columns` |
| Resolve duplicates | `remove_exact_duplicates`, `deduplicate_by_id` |
| Parse values | `cast_numeric`, `standardize_dates`, `standardize_booleans`, `extract_year_range` |
| Normalize labels | `standardize_categories`, `canonicalize_fuzzy_categories`, `standardize_entities` |
| Check relationships and anomalies | `validate_cross_column_rules`, `flag_near_duplicates`, `flag_outliers`, `flag_multivariate_anomalies` |
| Fill gaps or cap extremes | `impute_missing`, `cap_outliers` |
| Edit manually | `set_cell_value`, `replace_values`, `rename_column`, `delete_rows` |

</details>

---

## 🚀 Application Features

### ✨ Dashboard

- Drop a CSV or XLSX file into the upload area, select worksheets, or click **Try Random Sample (CSV / XLSX)** for a fresh synthetic example without attached rules.
- Choose **Attach Cleaning Rules (.json)** to reuse saved steps on matching columns. The rules skip planning and pass through the same safety gate. The uploader rejects a sheet with no matching columns and lists skipped targets for partial matches.
- Follow progress in the **Aurora Silk** view. Server-sent events (SSE) stream updates, with polling as a fallback.

### 🗂️ Workspace

- Search, filter, and sort the paginated **DuckDB/Parquet** grid. Filter counts reflect rows matching the search. Turn on **Diff** to compare `Modified` and `Estimated` cells.
- Edit a selected cell in the formula bar or select a header and use **Rename column**. Use `Ctrl+Z` to undo and `Ctrl+Y` to redo outside text fields.
- Ask the **Verification Assistant** about the active worksheet. Its suggestions update after edits and dismissals. If a provider is unavailable, the assistant can answer locally.
- Open **Quality & Audit** to inspect flags, review Pandera checks, and download a Markdown or JSON **Proof Report**.
- Saving a different value in a flagged cell clears its warning. **Undo** restores the previous value and warning.
- To keep the values as they are, open **Flagged Records** and use **Dismiss Flag** for one item or confirm **Dismiss All Flags** for the active sheet.
- **Export Rules (.json)** saves reusable pipeline steps for the source columns. Manual edits and dismissals stay in the session. **CSV**, **Parquet**, and **JSON** include the active sheet’s edits and renamed columns. **XLSX** includes every cleaned sheet and preserves unselected tabs.

### 📚 History

- Search saved sessions, open completed workspaces, export results, or delete a saved session. Workbook summaries use the first cleaned sheet.
- Review **Platform Telemetry** from `/api/metrics` for quality gains, latency, model calls, and safety interventions. Expand **Planning Modes** for counts of AI and local or saved-rule runs.

### ℹ️ About

Follow the pipeline from upload and profiling through planning, execution, and validation. Review the safeguards, browse the 25 approved operations, and explore the benchmark summary and technology stack.

---

## ⚙️ Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| [Backend API](backend/requirements.txt) | FastAPI, Uvicorn, Pydantic, pydantic-settings | Serve requests, validate plans, and load configuration. |
| AI integration | HTTPX | Send planning and assistant requests to configured providers. |
| File ingestion | openpyxl, charset-normalizer, ftfy, pyjanitor | Read workbooks, detect encoding, and normalize text and headers. |
| Data cleaning | pandas, NumPy, dateparser, RapidFuzz | Transform tables, parse dates, and match similar labels. |
| Analysis & validation | scikit-learn, Pandera | Detect anomalies and check the cleaned table against its schema. |
| Storage & queries | PyArrow, DuckDB, SQLite (Python `sqlite3`) | Write Parquet snapshots, query grid pages, and store session history. |
| [Frontend](frontend/package.json) | React 18, react-dom, TypeScript, Vite, lucide-react | Build and serve the dashboard, grid, and review tools. |
| Automated tests | pytest | Check the pipeline, safety rules, and API behavior. |

<details>
<summary>View the project structure</summary>

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI routes and session lifecycle
│   │   ├── config.py          # Limits, provider order and storage paths
│   │   ├── profiler.py        # File ingestion, types and quality scores
│   │   ├── ai_provider.py     # AI and local planners
│   │   ├── orchestrator.py    # Safety gate, pipeline, grid and exports
│   │   ├── operations.py      # Registered handlers and Pandera checks
│   │   ├── stats_engine.py    # Verification Assistant calculations
│   │   ├── database.py        # SQLite sessions and audit history
│   │   └── models.py          # Request, plan and response schemas
│   ├── tests/                 # Backend test suite
│   ├── evals/
│   │   ├── run_benchmark.py   # Synthetic benchmark runner
│   │   └── benchmark_report.json
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx            # Navigation and progress streaming
│   │   ├── api/client.ts      # FastAPI client
│   │   ├── pages/             # Dashboard, workspace, history and about
│   │   └── components/        # Grid, audit panel and assistant
│   ├── vite.config.ts         # Development proxy
│   └── package.json
├── .env.example               # Optional configuration template
└── .gitignore
```

</details>

---

## 🔒 Data & Privacy

- **Local storage.** By default, SQLite stores session history in `./storage/janitor.db`. Original uploads and Parquet snapshots live under `./storage/sessions/`.
- **External AI processing.** Optional remote planning sends column profiles, including frequent values. Assistant requests may include your question and computed results. Leave all provider keys blank for fully local runs.
- **Cleaning rules.** The exported rules file contains column names and operation parameters without raw dataset rows.
- **Sensitive information.** Keep `.env` and `storage/` private and out of version control. Both are covered by [`.gitignore`](.gitignore).

---

## 🛠️ Quick Start Guide

### 1. Prerequisites

Install Git, Python, Node.js, and npm. In Terminal 1, clone the repository and enter the project directory.

```bash
git clone https://github.com/AyushVishwakarma19/The-Data-Janitor.git
cd The-Data-Janitor
```

Open Terminal 2 in the same `The-Data-Janitor` directory.

**No API keys are required.** With provider keys unset, `LocalDeterministicEngine` handles planning locally.

### 2. Create and Activate a Virtual Environment

In Terminal 1, use the commands for your shell.

**Windows PowerShell**

```powershell
Set-Location backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```sh
cd backend
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Backend Dependencies

With the virtual environment active in `backend/`, run the following command.

```sh
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables (Optional)

Skip this step for local defaults. To enable remote planning or change limits, copy [`.env.example`](.env.example) to `.env` at the **repository root**. Set only the provider keys you intend to use. Restart the backend after changing settings.

**Optional frontend configuration.** Leave `VITE_API_BASE_URL` unset to use the local Vite proxy. To connect to Render, set the following variable in Vercel before building, or copy [`frontend/.env.example`](frontend/.env.example) to `frontend/.env` and set it there before starting Vite.

```dotenv
VITE_API_BASE_URL=https://the-data-janitor.onrender.com
```

The frontend adds `/api` automatically. On Render, include the frontend origin in `CORS_ORIGINS`.

<details>
<summary>View environment variables and defaults</summary>

The [backend settings](backend/app/config.py) apply when no overrides are supplied. The template changes the Gemini and OpenRouter failover models.

| Variable | Default | Purpose |
| --- | --- | --- |
| `AI_PROVIDER` | `groq` | Try this provider first, then the remaining configured providers in Groq, Gemini, OpenRouter order. |
| `AI_MODEL` | `openai/gpt-oss-120b` | Groq model. Set this to a compatible model when switching the preferred provider. |
| `AI_BASE_URL` | `https://api.groq.com/openai/v1` | Groq or custom OpenAI-compatible endpoint. |
| `AI_TIMEOUT_SECONDS` | `45` | Timeout per AI request. |
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | Empty | Enable individual providers. |
| `AI_API_KEY` | Empty | Generic key for the preferred provider. |
| `GEMINI_MODEL` | `gemini-2.5-flash` in template | Built-in fallback is `gemini-2.0-flash`. |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3-ultra:free` in template | Built-in fallback is `meta-llama/llama-3.3-70b-instruct:free`. |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` | Gemini endpoint. |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter endpoint. |
| `MAX_FILE_SIZE_MB`, `MAX_UPLOAD_MB` | `100`, unset | `MAX_UPLOAD_MB` overrides the file limit when set. |
| `MAX_ROWS` | `500000` | Maximum rows per CSV or selected worksheet. |
| `STORAGE_DIR`, `DATABASE_PATH` | `./storage`, `./storage/janitor.db` | Session files and SQLite database, relative to the repository root. |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated browser origins. |
| `API_ACCESS_TOKEN` | Unset | Requires a Bearer token or `X-API-Key` when set. The bundled frontend sends neither. |
| `SESSION_RETENTION_HOURS` | `72` | Expire sessions by upload time. Set to `0` to disable automatic cleanup. |

</details>

### 5. Run the Application

**Terminal 1 — FastAPI backend**

From `backend/` with the virtual environment active, start the API.

```sh
python -m uvicorn app.main:app --reload
```

**Terminal 2 — React/Vite frontend**

From the repository root, install the frontend dependencies and start Vite.

```sh
cd frontend
npm install
npm run dev
```

By default, Vite proxies `/api` to `http://127.0.0.1:8000`.

Open [http://localhost:5173](http://localhost:5173) → click **Try Random Sample (CSV / XLSX)** → inspect **Diff** in **Spreadsheet** → download the **Proof Report** under **Quality & Audit**.

<details>
<summary>View the FastAPI endpoints</summary>

The [FastAPI routes](backend/app/main.py) use the base URL `http://127.0.0.1:8000/api`. For multi-sheet sessions, pass `?sheet=` with a worksheet name to select the active sheet.

| Method | Path relative to `/api` | Purpose |
| --- | --- | --- |
| GET | `/health`, `/metrics` | Check runtime limits and AI status, or read aggregate telemetry. |
| GET | `/sample-datasets/{sample_name}` | Use `random` for a rotating sample. Optionally set `format` to `csv` or `xlsx`. |
| POST | `/inspect-workbook` | Preview worksheets and recommendations before upload. |
| POST | `/sessions/upload`, `/upload` | Queue a multipart `file` with optional `sheets`, `recipe` or `recipe_file`. Returns `session_id`. |
| GET | `/sessions`, `/sessions/{session_id}` | List saved sessions or inspect one session. |
| GET | `/sessions/{session_id}/status`, `/sessions/{session_id}/stream` | Poll progress or subscribe to SSE. |
| GET | `/sessions/{session_id}/grid` | Search, filter, sort and page through rows. `page_size` defaults to 100 (10–500). |
| POST | `/sessions/{session_id}/operations` | Edit a cell, replace values, rename a column or delete rows. |
| POST | `/sessions/{session_id}/undo`, `/sessions/{session_id}/redo` | Reverse or reapply a manual edit. |
| POST | `/sessions/{session_id}/flags/{flag_id}/dismiss`, `/sessions/{session_id}/flags/dismiss-all` | Dismiss one flag or all flags on the selected sheet. |
| POST | `/sessions/{session_id}/abbreviations/dismiss` | Dismiss an abbreviation suggestion. |
| POST | `/sessions/{session_id}/chat` | Send a `question` to the Verification Assistant. |
| GET | `/sessions/{session_id}/export` | Download data with `format` set to `csv`, `xlsx`, `parquet` or `json`. |
| GET | `/sessions/{session_id}/report`, `/sessions/{session_id}/recipe` | Download a Proof Report (`md` or `json`) or reusable cleaning rules (`json`). |
| DELETE | `/sessions/{session_id}` | Remove the session and its stored files. |

</details>

---

## 🧪 Running Automated Tests & Benchmarks

From `backend/` with the virtual environment active, run the suite and regenerate `evals/benchmark_report.json`.

```sh
python -m pytest -q tests
python evals/run_benchmark.py
```

From `frontend/`, type-check and build the production bundle.

```sh
npm run build
```

**Latest verified results**

- **93/93** backend tests passed across [8 test files](backend/tests/). The frontend production build also passed.
- **6/6** synthetic benchmark datasets passed **120/120** Pandera checks with **0 LLM calls**.
- Mean quality **83.93 → 98.15** (**+14.22 pts**) · Mean runtime **353.03 ms** per dataset.
- Imputation preserved **100%** of observed values (**0 overwrites**). On the 15 masked values, the linear fit achieved **MAE 2.024** and **RMSE 2.6101**.

The [saved benchmark report](backend/evals/benchmark_report.json) records the following results.

| Benchmark | Quality before → after | Lift (pts) | Pandera checks | Runtime (ms) |
| --- | ---: | ---: | ---: | ---: |
| HR workforce | 86.8 → 97.4 | +10.6 | 24/24 | 585.81 |
| Financial & accounting ledger | 82.7 → 95.0 | +12.3 | 22/22 | 440.18 |
| E-commerce & CRM | 87.7 → 97.9 | +10.2 | 26/26 | 285.12 |
| Warehouse & inventory | 90.0 → 100.0 | +10.0 | 16/16 | 207.66 |
| Multi-sheet Excel workbook | 75.5 → 100.0 | +24.5 | 19/19 | 271.08 |
| Masked ground-truth imputation | 80.9 → 98.6 | +17.7 | 13/13 | 328.30 |

---

## ⚠️ Important Notes

- **Local use requires no API key.** Add a provider key only if you want to use a cloud LLM.
- **Failover uses configured providers only.** The optional template settings `GEMINI_MODEL=gemini-2.5-flash` and `OPENROUTER_MODEL=nvidia/nemotron-3-ultra:free` select the backup models when Groq is preferred. If all configured providers fail, planning continues locally.
- **Domain review stays with the analyst.** Pandera verifies structure and types. Check numeric-looking category codes, local phone formats, and other domain-specific values before exporting.

---

**The Data Janitor** · Deterministic-First Data Cleaning Platform · Built with Python, FastAPI, React, TypeScript, DuckDB, Parquet, and Pandera.
