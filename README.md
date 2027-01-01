<p align="center">
  <img src="docs/assets/logo.svg" alt="Analytiq Logo" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-Proprietary-red.svg" alt="License: Proprietary" />
  <img src="https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Frontend-React%2019-61DAFB.svg?logo=react&logoColor=white" alt="React 19" />
  <img src="https://img.shields.io/badge/Language-TypeScript-3178C6.svg?logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/AI-Groq%20%7C%20Gemini-orange.svg" alt="AI Services" />
  <img src="https://img.shields.io/badge/Docker-Supported-blue.svg?logo=docker&logoColor=white" alt="Docker" />
</p>

<br />

---

### 🔬 **Analytiq** is a premium, enterprise-grade AI-powered data analytics and business intelligence platform.

Rebuilt from the ground up as a production-ready application, it pairs a fast **FastAPI Python backend** with a highly interactive **React 19 + TypeScript frontend**. It features a draggable Power BI-style dashboard, multimodal RAG studio, auto-ML pipelines, statistical EDA, and auto-generated senior-analyst PDF reports.

<p align="center">
  <img src="docs/assets/dashboard_mockup.png" alt="Analytiq Dashboard Mockup" width="100%" style="border-radius: 12px; box-shadow: 0 8px 30px rgba(0,0,0,0.3);" />
</p>

---

## 🗺️ Architectural Flow

Here is the high-level architecture and system flow of the Analytiq ecosystem:

```mermaid
graph TD
    subgraph Frontend [React 19 Frontend]
        UI["Vite & Tailwind Dashboard"] --> Auth["Auth Gate"]
        UI --> DS_Grid["Draggable Grid (react-grid-layout)"]
        DS_Grid --> Plotly["Plotly.js Dynamic Visualizations"]
        UI --> ChatUI["AI Chat Interface"]
        UI --> RAGStudio["RAG KB Management"]
    end

    subgraph Backend [FastAPI Backend]
        API["FastAPI Router"] --> Store["Dataset Store"]
        API --> Cleaner["Auto-Cleaner Engine"]
        API --> EDA["Deep EDA Engine"]
        API --> BI["BI Root Cause & Segment Engine"]
        API --> ML["ML AutoML Leaderboard"]
        API --> RAG["RAG Service"]
        API --> PDF["ReportLab PDF Builder"]
    end

    subgraph AI_Services [AI & LLM Services]
        RAG --> GeminiEmbed["Gemini embeddings"]
        ChatUI --> ToolDispatch["Safe Tool Dispatcher"]
        ToolDispatch --> Models["Claude / Groq / Gemini / a local model"]
        RAG --> Models
    end

    subgraph Data_Sources [Data Sources & KB]
        CSV["CSV / Excel / JSON Files"] --> API
        Docs["PDF / DOCX / Spreadsheets / Media"] --> RAG
    end

    style Frontend fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style Backend fill:#0f172a,stroke:#8b5cf6,stroke-width:2px,color:#fff
    style AI_Services fill:#0f172a,stroke:#06b6d4,stroke-width:2px,color:#fff
    style Data_Sources fill:#1e293b,stroke:#475569,stroke-width:1px,color:#fff
```

---

## ✨ Enterprise Features

| Category | Feature | Description |
|---|---|---|
| 📥 **Smart Ingestion** | **Robust Upload** | Handles CSV, Multi-Sheet Excel, and JSON files up to 50 MB (`MAX_FILE_MB`) with strict dirty-data tolerance. |
| 📑 **Office Sheets** | **Reads Them as They Are** | A title above the table, column names over two rows, merged labels, a column for each month, "Total" rows (left out of the sums only when they really add up), two years side by side, income and expenses in one column, several currencies. Dates are read day first unless the file shows otherwise. Whatever was left out or read differently is said on the upload page and in the report. |
| 🏦 **Bank Statements** | **Cash Flow Report** | What came in, what went out, what was left over by month, where the money went, and how low the balance fell, from a bank's own CSV or Excel export. |
| 🧹 **Data Sanitization** | **Data Quality Hub** | Instant per-column quality profiling, outlier detection, and one-click auto-cleaning with undo features. |
| 📊 **BI & Analytics** | **Power BI Dashboard** | Draggable, resizable layout tiles, dynamic KPI strip, custom tile builder, and automatic cross-filtering. |
| 🔬 **Statistical Suite** | **Deep EDA** | Normality testing, distribution fitting, time-series stationarity checks, ANOVA, and VIF calculations. |
| 💡 **Strategic Insights** | **Business Intel** | Domain-aware insight cards (HR/Sales/E-commerce), Root Cause analysis, cohort tracking, and Pareto charts. |
| 🤖 **Automated ML** | **Predictive modeling** | Auto task detection (Classification/Regression), CV leaderboard scoring, and feature importance mappings. |
| 💬 **AI Copilot** | **Safe Chat Agent** | Plain-English query processor -> secure tool dispatcher (no code execution) -> interactive charts and tables. |
| 🧠 **Knowledge Store** | **RAG Studio** | Custom local vector index ingestion of PDFs, DOCX, CSVs, and video/images via Gemini Vision embeddings. |
| 📄 **Executive Reports** | **Document Generator** | Beautifully styled ReportLab PDF reports in English or Hindi: cover page, contents, findings, benchmarks and charts, each with its explanation. Every figure and sentence is calculated from the data; no AI model writes any of it. |

---

## 🛠️ The Tech Stack

```
Backend ──── FastAPI · pandas · scikit-learn · scipy · statsmodels · ReportLab
Frontend ─── React 19 · TypeScript · Tailwind CSS 4 · Plotly.js · Zustand
AI ───────── Claude · Groq · Google Gemini (vision, embeddings) · a local model; all optional
RAG ──────── Custom NumPy Vector Store · Gemini embeddings (local fallback)
Deployment ─ Docker · Render / Railway
```

---

## 🚀 Local Development

### 1. Backend Setup (Python 3.11+)
```bash
# Navigate to the backend directory
cd backend

# Install dependencies — exact, tested versions (requirements.txt is a
# lockfile compiled from requirements.in; edit the .in file and recompile:
#   uv pip compile requirements.in --python-version 3.11 -o requirements.txt)
pip install -r requirements.txt

# Create environment configuration
cp .env.example .env          # then set what you need: every line is optional

# Start the server (runs on http://localhost:8000)
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend Setup (Node.js 20+)
```bash
# Navigate to the frontend directory
cd frontend

# Install node dependencies
npm install

# Start local development server (proxies /api to port 8000)
npm run dev
```

### 3. Running Automated Tests
```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest -q
cd frontend && npm run lint && npm test
cd frontend && npx playwright test     # the whole app in a browser
```

---

## 🔑 Configuration & Keys

The app runs without any key: every analysis, dashboard, forecast, model and PDF report is calculated by the app itself. Keys add AI Chat, answers and reports from your documents, and reading tables out of photos and videos. The main settings are below; [`backend/.env.example`](backend/.env.example) lists all of them with their defaults. A value that cannot be right stops the server with the name of the setting, and settings that would quietly do something else than you meant are listed on `/admin`.

| Environment Variable | Source | Functionality |
|---|---|---|
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) | Claude answers AI Chat and writes answers and reports from a knowledge base, before the other cloud providers (which remain fallbacks). `CLAUDE_MODEL` defaults to `claude-opus-5-5`. Paid per use; refused in `LLM_PRIVACY_MODE` like every cloud model. |
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) | AI Chat, and answers from a knowledge base when no other model gives one. `GROQ_MODEL` defaults to `openai/gpt-oss-120b`. |
| `GEMINI_API_KEY` | [aistudio.google.com](https://aistudio.google.com) | Reading photos and videos (nothing else can), a better search in knowledge bases, and chat and document answers. `GEMINI_MODEL` defaults to `gemini-3.6-flash`. |
| `APP_ADMIN_KEY` | you choose | Master key for account management (`/api/admin/*`). Unset + zero accounts created = open/no-auth (local dev only), unless `REQUIRE_AUTH=1`. `APP_PASSWORD` also works as a fallback name. |
| `REQUIRE_AUTH` | set by the Docker image | `1` never runs without sign-in: a server with no admin key and no accounts refuses every request (and `/api/health` reports `setup_required`) instead of opening to anyone. |
| `DATA_TTL_DAYS` | you choose | Days before an uploaded dataset or RAG knowledge base is auto-deleted. Default `30`. Set `0` to disable expiry entirely. |
| `CLEANUP_INTERVAL_HOURS` | you choose | How often the expiry sweep runs in the background. Default `6`. A sweep also runs once at startup, and can be triggered manually via `POST /api/admin/cleanup`. |
| `APP_SECRET` | you choose | Signs client login tokens. Optional: made on the first start and kept in `DATA_DIR/.secret_key`, or in the shared database when `DATABASE_URL` is set, so that all servers accept the same tokens. |
| `TOKEN_TTL_DAYS` | you choose | How long a client's login session lasts before they must sign in again. Default `30`. |
| `APP_PUBLIC_URL` | your deployment | The address clients use (e.g. `https://analytiq.example.com`), for the links in emails, report downloads, the connector address and the return from a payment. Known by itself on Render and Railway unless you use your own domain. Elsewhere, confirmation and password reset emails are not sent until it is set: an address taken from the request could be somebody else's. |
| `DATABASE_URL`, `S3_BUCKET`, `S3_*` | your database and bucket | Running more than one server: a PostgreSQL database they share, and S3-compatible storage for clients' files. See [docs/OPERATIONS.md](docs/OPERATIONS.md). |
| `CLAMD_HOST` / `CLAMD_PORT` / `CLAMD_SOCKET` | your ClamAV daemon | Optional antivirus scan of every upload (e.g. the `clamav/clamav` Docker image on port 3310). Content checks — renamed programs, macro workbooks, compression bombs, encrypted workbooks — always run; with these set, each file is also scanned and refused if flagged. A configured scanner that is down makes uploads fail closed (503). |
| `FREE_DAILY_CREDITS`, `CREDIT_COSTS`, `CREDIT_PACKS`, `FREE_USERS`, `SIGNUP_ENABLED` | you choose | Free credits a day (5), what reports/training/chat cost, the packs on sale, usernames never charged, and whether anyone may sign up. Mistyped prices stop the server instead of selling at the built-in ones. See [docs/OPERATIONS.md](docs/OPERATIONS.md#credits-and-payments). |
| `RAZORPAY_*`, `STRIPE_*`, `PAYPAL_*` | the provider's dashboard | Selling credit packs: Razorpay (UPI, cards, netbanking), Stripe Checkout, PayPal. Each is on once its keys are set. |
| `TURNSTILE_SITE_KEY`, `TURNSTILE_SECRET`, `FREE_CREDITS_PER_NETWORK` | Cloudflare / you | Robot check on sign-up, and the daily free credits shared by accounts from one network (30). |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM` | your mail service | Email confirmation at sign-up (free credits start after it), password reset by email, and receipts. |
| `UPI_ID`, `UPI_PAYEE_NAME` | your UPI | Direct UPI transfers: the buyer scans a QR code, enters the UTR, and you approve it on `/admin`. |
| `GSTIN`, `GST_RATE`, `INVOICE_SAC`, `INVOICE_PREFIX` | you / your CA | Numbered tax invoices (with GSTIN: the buyer's State, and CGST and SGST or IGST) or receipts for every purchase. |
| `BUSINESS_NAME`, `BUSINESS_ADDRESS`, `BUSINESS_PHONE` | you | Shown on the public Contact, Terms, Privacy and Refund pages that payment providers check. |
| `LLM_PRIVACY_MODE` | you choose | `1` forbids sending client data to any cloud model: AI Chat and knowledge-base answers use only the local model (`LOCAL_LLM_URL` / `LOCAL_LLM_MODEL`), documents are indexed on the server, and photos and videos are refused. |

### 🎬 Video-to-dataset extraction

Uploading a video of a table/spreadsheet/dashboard (`POST /api/datasets/extract-from-video`) extracts a handful of visually-distinct frames locally with **ffmpeg** — free, no API cost — then runs each frame through the same image-table-extraction path as a photo upload, merging the results. This is why the Docker image installs `ffmpeg`; if you deploy without Docker (a bare `pip install` on your own host), install `ffmpeg` yourself or this one endpoint will return a clear "ffmpeg is not installed" error while everything else keeps working.


### 👥 Multi-tenant clients

Each client gets their own account and only ever sees their own datasets and RAG knowledge bases — enforced both by an ownership check on every request and by separate storage for each client. Onboard a client:

```bash
curl -X POST https://your-deployment/api/admin/users \
  -H "Authorization: Bearer $APP_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"username": "acme_corp", "password": "a-strong-password"}'
```

Usernames are 1–64 characters of `a-z 0-9 . _ -` (case-insensitive; `admin` and `local` are reserved), because each one becomes a storage directory. Passwords need at least 8 characters. After 10 failed sign-ins on one username from one address within 15 minutes, further attempts from there get `429` until the window passes; after 100 from anywhere, every attempt on it does.

They then log in at `/api/auth/login` with that username/password (the app's login screen does this for them) and get a token scoped to only their own data. To offboard a client — this **permanently deletes every dataset and knowledge base they own**, not just their login:

```bash
curl -X DELETE https://your-deployment/api/admin/users/acme_corp \
  -H "Authorization: Bearer $APP_ADMIN_KEY"
```

List current clients with `GET /api/admin/users` (same admin header). The same actions, with password resets, backups and recent errors, are on the `/admin` screen.

### 🤖 Using Analytiq from Claude, with no API key

A client with their own Claude account connects it to their Analytiq account from **Account → Use Analytiq in Claude**: create a key, then add a custom connector in Claude with the address and header the page shows. They ask in plain words; Analytiq computes and Claude writes. Nothing is set on the server for this. See [docs/MCP.md](docs/MCP.md).

### ✅ Verifying your GROQ/GEMINI keys actually work

An AI assistant helping you set this up can't reach `api.groq.com` or
`generativelanguage.googleapis.com` to test a key for you — both are
outside what its sandbox can call. Run this yourself instead (takes a
few seconds, your key never leaves your machine):

```bash
cd backend
python3 scripts/check_api_keys.py
```

It makes one minimal real call to each provider and tells you plainly
whether each key works, and the actual error if not.



### 🤖 Using Analytiq from Claude (MCP)
Analytiq's analysis is available to Claude as tools: locally for Claude Desktop and Claude Code, and remotely at `/mcp/` for claude.ai and teams. Claude receives computed summaries instead of reading the data, which is far cheaper and keeps every figure tested. Setup: [docs/MCP.md](docs/MCP.md).

**Install as a Claude Code plugin** (Python 3.11+ required; dependencies install automatically on first use):

```bash
/plugin install analytiq --marketplace Shweta-Mishra-ai/Analytiq
```

On Claude Code versions before 2.1.275, add the marketplace first: `/plugin marketplace add Shweta-Mishra-ai/Analytiq`, then `/plugin install analytiq@analytiq`.

Or, from a checkout of this repository:

```bash
claude mcp add --transport stdio --env PYTHONPATH=$(pwd)/backend analytiq -- python -m app.mcp_server
```

---

## ☁️ Deployment Guides

Before serving clients, read **[docs/OPERATIONS.md](docs/OPERATIONS.md)**: memory and
limit settings, the `/admin` screen for client accounts, backups, and how to trace an
error a client reports.

### **Render Deployment**
1. Push this code repository to GitHub.
2. Link your repository in Render and create a **Web Service** using the Blueprint configuration in `render.yaml`.
3. In the Render Dashboard set `APP_ADMIN_KEY` and `APP_PUBLIC_URL`. The AI keys (`ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`) are optional: without one the app shows its calculated findings, and clients can still use Analytiq from their own Claude account (see below).

The Blueprint creates a service named `analytiq` with a disk named `analytiq-data`. If you already run a service created from an earlier version of this file under another name, Render treats the new name as a new service with an empty disk: download a backup from `/admin` on the old one and restore it on the new one, or keep the old name in your copy of `render.yaml`.

### **Railway Deployment**
1. Initialize a new project on Railway from your repository.
2. Railway will automatically detect the root `Dockerfile` and build a multi-stage production container.
3. Configure variables and deploy.

### **Manual Docker Execution**
```bash
# Build the container
docker build -t analytiq-platform .

# Run the container with the settings in backend/.env. APP_ADMIN_KEY must be
# one of them: the image refuses every request without it.
docker run -p 8000:8000 \
  --env-file backend/.env \
  -v analytiq-data:/srv/data \
  analytiq-platform
```

---

## 📝 License

This software is subject to a proprietary license. 
Copyright © 2026 Shweta Mishra. All rights reserved. Unauthorized distribution, copying, or modification is prohibited.
