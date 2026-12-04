<p align="center">
  <img src="docs/assets/hero.svg" width="100%" alt="InternPulse: type a request like 'remote ML internship, but not Stripe' and get ranked live roles"/>
</p>

<h1 align="center">InternPulse</h1>
<p align="center"><b>AI agent for off-campus internships &amp; startup jobs</b></p>

<p align="center">
  <a href="https://internpulse-xi.vercel.app/"><img src="https://img.shields.io/badge/Live_demo-internpulse--xi.vercel.app-14264a?style=for-the-badge" alt="Live demo"/></a>
  <a href="https://internpulse-tdqw.onrender.com/docs"><img src="https://img.shields.io/badge/API_docs-Swagger-9c1c60?style=for-the-badge" alt="API docs"/></a>
</p>
<p align="center">
  <a href="https://github.com/rohanjune2004-max/internpulse/actions/workflows/evals.yml"><img src="https://github.com/rohanjune2004-max/internpulse/actions/workflows/evals.yml/badge.svg" alt="CI evals"/></a>
  <a href="https://github.com/rohanjune2004-max/internpulse/actions/workflows/sync.yml"><img src="https://github.com/rohanjune2004-max/internpulse/actions/workflows/sync.yml/badge.svg" alt="Job sync"/></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&amp;logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/React-18-61DAFB?logo=react&amp;logoColor=black" alt="React 18"/>
  <img src="https://img.shields.io/badge/Postgres-pgvector-4169E1?logo=postgresql&amp;logoColor=white" alt="Postgres + pgvector"/>
  <img src="https://img.shields.io/badge/Gemini-tool_calling-8E75B2?logo=googlegemini&amp;logoColor=white" alt="Gemini"/>
</p>

An end-to-end **AI career discovery & personalized job-matching agent** built for students and early-career engineers. InternPulse continuously ingests live tech and internship postings from **34 verified Greenhouse, Lever, and Ashby boards** (**980+ active jobs**), serves **two-stage hybrid semantic search + personalization + grounded match reasons** over PostgreSQL (`pgvector`), and powers a **stateful native tool-calling agent** with persistent two-tier memory and automated evaluations.

<p align="center">
  <a href="#the-interface">Interface</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#deep-dives">Deep dives</a> ·
  <a href="#evaluation-results">Evals</a> ·
  <a href="#running-locally">Run locally</a> ·
  <a href="#api-reference">API</a>
</p>

---

## The Interface

<p align="center">
  <img src="docs/assets/screenshot.png" width="100%" alt="InternPulse: navy header with live job counts, a career assistant with a three-step guide on the left, and open roles with company monograms, level tags and highlighted why-it-matches reasons on the right"/>
</p>

One rule drives the colours: **navy for structure, light yellow for what matters, grey for the page, and magenta only for job level and saved state.**

| Area | What you see |
| :--- | :--- |
| **Header** | The yellow briefcase-and-pulse logo, the tagline *Find your first role*, and live counts (open jobs, internships, companies) pulled from `/api/stats` |
| **Career assistant** | A three-step starter guide (*Search openings*, *Check your fit*, *Remember preferences*) that disappears once you start chatting, plus one-tap example prompts |
| **Open roles** | Each listing shows a company monogram, a location pin, a magenta level tag and a yellow Remote tag. The grounded *Why it matches* line is highlighted in yellow, and every listing has **Save**, **Not for me**, **Check my fit** and **Apply ↗** |
| **Details** | Small inline SVG icons (no icon library), Archivo headings, Source Sans 3 body text and Source Serif 4 italics for the match reasons, plus the search time beside the results |

---

## Features

* **Live job feed:** about 980 active tech jobs, including internships and early-career roles, from 34 company boards on Greenhouse, Lever and Ashby, refreshed every 6 hours.
* **Hybrid search:** keyword (BM25) and semantic (vector) search run together and are merged, with optional Cohere reranking. Filter by location or remote-only.
* **AI agent chat:** ask in plain English ("remote backend internships, not Stripe"). The agent searches, opens postings, compares them to your resume, and remembers your preferences across conversations.
* **Resume fit check:** upload a PDF resume. It is parsed into a structured profile, every card shows a grounded "Why it matches" line, and **Check my fit** asks the assistant for a skills-gap read on that role.
* **Save / dismiss:** dismissed jobs and excluded companies are filtered out in SQL, not just hidden by the prompt.
* **Works on mobile:** side-by-side panels on desktop, Assistant / Jobs tabs on phones and tablets.

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Frontend | React 18, TypeScript, Vite, react-markdown, inline SVG icons; Archivo, Source Sans 3 and Source Serif 4 type (deployed on Vercel) |
| Backend | Python 3.12, FastAPI, Pydantic, psycopg 3 async pool (deployed on Render via Docker) |
| Database | PostgreSQL + `pgvector` (HNSW index) on Neon |
| AI | Google Gemini (`google-genai`) for chat, tool calling and 768-dim embeddings; Cohere Rerank v3.5 (optional) |
| Tooling | `uv`, pytest, ruff, GitHub Actions (CI evals + 6-hourly sync cron) |

---

## How It Works

<p align="center">
  <img src="docs/assets/flow.svg" width="100%" alt="Animated data flow from job boards through sync, Postgres and the search engine, agent and resume parser to the React UI"/>
</p>

**The life of one request**, from a job posting appearing on a company board to a ranked card on your screen:

| Step | What happens | Where in the code |
| :---: | :--- | :--- |
| **1** | A cron job pulls postings from 34 Greenhouse, Lever and Ashby boards | `ingestion/sources.py`, [`sync.yml`](.github/workflows/sync.yml) |
| **2** | Each posting is hashed. Only new or edited ones are embedded with Gemini; closed ones are soft-deleted | `ingestion/sync.py` |
| **3** | Jobs and their 768-d vectors land in Postgres with an HNSW index | `db.py` |
| **4** | You type or chat. Keyword and vector search run in parallel and are fused | `search/engine.py` |
| **5** | The agent decides which tools to call, remembering preferences like "no Stripe" | `agent/loop.py`, `agent/tools.py`, `agent/memory.py` |
| **6** | The answer streams back over SSE with cited job IDs and "why this match" reasons | `main.py`, `frontend/src/App.tsx` |

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant UI as React UI
    participant API as FastAPI
    participant AG as Gemini agent
    participant SE as Search engine
    participant DB as Postgres + pgvector
    U->>UI: "Remote backend internships, hide Stripe"
    UI->>API: POST /api/agent/chat (Bearer token)
    API->>AG: message + recent chat + memories
    AG->>DB: remember_preference(excluded: Stripe)
    AG->>SE: search_jobs("backend intern", remote)
    SE->>DB: BM25 ‖ HNSW vector (WHERE company NOT IN …)
    DB-->>SE: candidates
    SE-->>AG: fused, personalized top-k + reasons
    AG-->>API: answer citing [#id]s
    API-->>UI: SSE stream + job cards
    UI-->>U: ranked roles, Stripe gone
```

<details>
<summary><b>Static architecture diagram</b></summary>

```mermaid
flowchart LR
    ATS["Live ATS APIs\n(Greenhouse · Lever · Ashby)"] -->|"Incremental Sync (6h Cron)\nSHA-256 hash diff + Tombstoning"| PG[("PostgreSQL + pgvector\njobs · users · interactions\nconversations · user_memories")]
    UI["Responsive React + TS UI\n(Desktop Split + Mobile Tabs)"] -->|"POST /api/search"| Search["2-Stage Search Engine\n1. Concurrent OR-BM25 + HNSW Vector (Weighted RRF)\n2. Optional Cohere Rerank + Personalization + Match Reasons"]
    UI -->|"POST /api/agent/chat (SSE)"| Agent["Native Gemini Tool-Calling Agent\nsearch_jobs · get_job_details\nsave_or_dismiss · compare_to_resume\nremember_preference"]
    UI -->|"POST /api/users/:id/resume"| Resume["PDF Parser + Pydantic\nStructured Extraction w/ Retry"]
    Search <--> PG
    Agent <--> Search
    Agent <--> PG
    Resume --> PG
```

</details>

---

## Deep Dives

### 🔎 Two-stage hybrid search

<p align="center">
  <img src="docs/assets/search.svg" width="100%" alt="Animated hybrid search: BM25 and vector lanes fused by weighted RRF, then personalized into a ranked list"/>
</p>

* **Stage 1:** OR-style BM25 (`to_tsquery` + `ts_rank_cd`) and pgvector HNSW cosine search run concurrently with `asyncio.gather`. Both lanes share the same SQL `WHERE` clause, so excluded companies, dismissed jobs and location filters are enforced by the database, not by the prompt.
* **Fusion:** Weighted Reciprocal Rank Fusion (`0.35 × BM25 + 0.65 × vector`) picked from the whole-corpus eval below.
* **Stage 2:** optional Cohere Rerank v3.5, then personalization (resume skills, similarity to saved roles, a penalty for roles like ones you dismissed) and deterministic "why this match" reasons.

### 🤖 Inside one agent turn

<p align="center">
  <img src="docs/assets/agent.svg" width="100%" alt="Animated agent turn: Gemini calls remember_preference, search_jobs and get_job_details, memory stores the exclusion, and a guard blocks writes after job text is read"/>
</p>

* **Native tool calling** on `google-genai` (no agent framework): 5 tools, at most 5 tool rounds per turn, multi-model fallback and a hard 28 s timeout.
* **Two-tier memory:** a short-term chat window, plus long-term `preferences_json` (applied as SQL filters) and embedded episodic facts recalled by similarity.
* **Untrusted-text guard:** job postings are written by third parties. Once the agent has read one in full, any `remember_preference` call or dismissal is refused for the rest of that turn, so text planted in a posting can't quietly change your settings.

### 🔄 Incremental sync

<p align="center">
  <img src="docs/assets/sync.svg" width="100%" alt="Animated incremental sync: postings pass a SHA-256 hash gate and are routed as unchanged, edited, new or gone"/>
</p>

* A **SHA-256 `content_hash`** decides what to do with every posting, so unchanged jobs cost **0 embedding calls**.
* Closed roles are **soft-deleted** (`is_active = FALSE`), and only for boards whose fetch succeeded, so one flaky board never wipes its jobs.
* Runs every 6 hours from [`sync.yml`](.github/workflows/sync.yml), with batches of 25 and `retryDelay`-aware backoff on rate limits.

---

## Key Engineering Highlights

* **Constantly Changing Index (Incremental Sync + Tombstoning):** Pulls live postings from 34 verified public ATS APIs (Razorpay, CRED, Meesho, Stripe, Figma, Vercel, Anthropic, Databricks, Notion, Linear, Ramp, Perplexity, Supabase, etc.). Uses **SHA-256 `content_hash` diffing** to skip unchanged postings (0 embedding API calls), re-embed edits, and **soft-delete (`is_active = FALSE`)** closed roles *only* for boards whose fetch succeeded. Automated every 6 hours via GitHub Actions ([sync.yml](.github/workflows/sync.yml)).
* **Single-Store Hybrid Search, SQL Exclusions & Grounded Match Reasons (`PostgreSQL` + `pgvector`):**
  * Runs **OR-style Postgres full-text search** (`to_tsquery` with `|` ranked by `ts_rank_cd`) and **768-dim `pgvector` HNSW cosine search** concurrently via `asyncio.gather`, fusing candidates with **Weighted RRF (`0.35 BM25 + 0.65 Vector`)**.
  * Enforces user preferences (**excluded companies**, **dismissed job IDs**, strict location/remote filters) deterministically in SQL `WHERE` clauses—never relying solely on LLM prompts.
  * Generates deterministic, zero-hallucination **grounded `"Why this match"` reasons** per card from observed resume skill overlap, title tokens, retrieval rank signals, and saved-role affinity.
* **Native Tool-Calling Agent & Two-Tier Memory:** Built directly on `google-genai` function declarations (no heavy agent frameworks) with 5 tools, SSE streaming, hard 28s HTTP timeouts, multi-model fallback (`gemini-3.5-flash-lite` → `3.1-flash-lite` → `3.8-flash`), and two-tier Postgres memory (short-term chat window + structured `preferences_json` + embedded episodic facts in `user_memories`).
* **Strict Pydantic Structured Outputs:** Resume PDFs → `CandidateProfile` and JDs → `StructuredJobRequirements` validated via Pydantic with automatic error-feedback retry on schema violations.

---

## Evaluation Results

> **Note:** these figures were recorded before later changes to role classification and the eval checks (and the skill check then used substring matching). Re-run the evals before relying on them. Retrieval labels are keyword heuristics, and the RRF weights were not validated on a held-out query set. Citation validity only checks that cited job IDs exist.

### 1. Whole-Corpus Retrieval Benchmark (`backend/evals/eval_retrieval.py`)

Evaluated across **20 engineering & early-career queries** against the **entire live corpus of 988 active jobs** using **deterministic word-boundary (`\b...\b`) heuristic relevance labels (0–3)**. Ideal DCG@10 and `Recall@10` are computed over **all 988 active jobs** (not pooled from only the 4 systems), and `StrongHit@10` / `MRR@10` require **grade 3** to prevent metric saturation.

| Search Mode | StrongHit@10 (g3) | Recall@10 (g3) | MRR@10 (g3) | Whole-Corpus NDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| **Fair OR-BM25** (`to_tsquery` + `ts_rank_cd`) | `0.895` | `0.368` | `0.512` | `0.561` |
| **Vector Only** (`pgvector` HNSW) | `1.000` | `0.550` | `0.867` | `0.773` |
| **Weighted Hybrid RRF (`0.35 BM25 + 0.65 Vector`)** | **`1.000`** | **`0.583`** | **`0.895`** | **`0.788`** |
| **Weighted Hybrid + Cohere Rerank v3.5** | `0.947` | `0.544` | `0.798` | `0.754` |

**Measured v1 → v2 → v3 Iterations:**
1. **Eliminated AND-BM25 Strawman & Equal-RRF Drag:** Replacing `websearch_to_tsquery` (strict AND) with OR-style `to_tsquery` raised BM25 fairness (`NDCG@10: 0.466 → 0.561`), and tuning **Weighted RRF (`0.35 / 0.65`)** lifted Hybrid above **both** BM25 (**+58% Recall@10**, **+75% MRR@10**, **+40% NDCG@10**) and pure Vector on Recall@10, MRR@10 and NDCG@10 (StrongHit@10 ties at 1.000; the margin is small on 20 queries) (`Recall@10: 0.550 → 0.583`, `MRR@10: 0.867 → 0.895`, `NDCG@10: 0.773 → 0.788`).
2. **Eval-Driven Default Selection:** Because Weighted Hybrid RRF outperformed Cohere Rerank v3.5 on whole-corpus `Recall@10` (`0.583` vs `0.544`) and `NDCG@10` (`0.788` vs `0.754`) while cutting latency dramatically, we set **Weighted Hybrid RRF** as the default production search mode (keeping Cohere Rerank selectable in the UI).
3. **Production Latency (Warm Render US-East → Neon US-East):** Co-located warm search latency is measured separately over 50 live requests in `backend/evals/latency_results.json` (see Warm Latency section below).

### 2. Retrieval Failure Analysis (Worst Queries Inspected)

Inspecting the lowest-scoring queries in `backend/evals/retrieval_results.json` surfaced real signal about both ranking and heuristic evaluation limits:
* **`"database storage engine postgres internals"` (`NDCG@10 = 0.565` under heuristic grader):** Hybrid + Rerank ranked **`Supabase — OrioleDB Developer (#894)`** at #1 and **`Databricks — SWE, Database Engine Internals (#373)`** at #3. OrioleDB *is* a PostgreSQL storage engine, yet our word-boundary rubric capped it at grade `2` because the title didn't literally contain `"postgres"`, while giving grade `3` to `"Database Support Engineer"`. **Takeaway:** Exposes the exact ceiling of regex rubrics and motivates graduating to human-verified / LLM-judge qrels.
* **`"search ranking recommendation systems ml"` (`NDCG@10 = 0.496`):** BM25 surfaced `Scale AI — Frontier Agents Engineer` (grade 0) due to generic mentions of `"systems"` and `"search"`. Hybrid + Rerank promoted `Perplexity — ML Engineer, Search (#798, grade 3)` to #2, while `Discord — Staff SWE, ML (Consumer Revenue)` ranked #1 due to ad-ranking overlap in its JD.
* **`"python backend software engineer internship"` (`NDCG@10 = 0.429`):** Retrieval returned true SWE internships (`MongoDB — SWE Intern`, `Palantir — SWE Intern - Infrastructure`), whereas the keyword rubric gave grade `3` to `Analytics Engineer Intern` and `Data Engineer Intern` because their short summaries explicitly listed `Python + SQL`.

### 3. Hardened LLM Agent, E2E Memory & Messy Schema Evals (`backend/evals/eval_agent.py`)

Each scenario runs with an **isolated fresh `user_id`** (zero cross-test leakage):

| Dimension | Measured Result |
| :--- | :--- |
| **Tool-Selection Accuracy (16 scenarios: all 5 tools + 3 no-tool turns)** | **`100%` expected (16/16)** · **`93.8%` exact (15/16)** *(1 case called `compare_to_resume` + `get_job_details`)* |
| **Citation Validity (non-vacuous: `cited_ids - valid_ids`)** | **`100%` (16/16)** *(0 hallucinated `[#ID]` citations)* |
| **End-to-End Cross-Session Memory + SQL Exclusion (`Stripe`)** | **`PASS`** (`baseline=10 Stripe hits` → user excludes Stripe → new conversation + SQL search returns **`0` Stripe hits**) |
| **Messy Resume Structured Extraction (6 noisy resumes)** | **`100%` field pass (6/6)** *(exact `graduation_year` incl. `null` + all hand-labeled skills; `1.0` avg attempts)* |
| **Deterministic CI Suite (`.github/workflows/evals.yml`)** | **Runs on every push** *(OR-tsquery, `\b` grader, non-vacuous citation check, SQL filter, mocked-LLM Pydantic retry)* |

### 4. Warm Production Latency Benchmark (`backend/evals/latency_results.json`)
Measured server-side across **50 warm live requests** (after 3 warmup calls) against deployed **Render Virginia (`us-east`) → Neon Ohio (`us-east-2`)** in default **Weighted Hybrid RRF** mode over 988 active jobs:

| Metric | Warm Production Latency |
| :--- | :---: |
| **p50 (median)** | **`265.4 ms`** |
| **p95** | **`292.4 ms`** |
| **Mean (min – max)** | `263.9 ms` (`228.5 – 305.2 ms`) |

---

## Real Production Lessons Solved

* **Neon `pgvector` Bootstrap Ordering:** Running `CREATE EXTENSION IF NOT EXISTS vector` on a dedicated bootstrap connection *before* opening `AsyncConnectionPool(configure=register_vector_async)` prevents startup failures on fresh databases.
* **Serverless Postgres TLS Drops:** Enabled `AsyncConnectionPool.check_connection` + `max_idle=60` to recycle idle Neon serverless pooler sockets cleanly.
* **Free-Tier Embedding Rate Limits (30k TPM):** Switched ingestion to compact high-signal payloads (~850 chars), chunked Postgres commits (25 jobs/batch), and `retryDelay`-aware 429 backoff.
* **LLM Latency Spikes & DB Locks:** Added hard 28s HTTP timeouts, multi-model fallback across verified Gemini Flash models, and moved LLM enrichment outside Postgres transactions.

---

## Known Limitations

* Guest sessions are signed tokens, not accounts; there is no rate limiting.
* Job text is untrusted: after the agent reads a full posting, preference changes and dismissals are refused for that turn (unit-tested with a mocked model). Short summaries in search results are covered only by a prompt rule, and no live-model injection eval exists yet.

---

## Project Structure

```
internpulse/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app and routes
│   │   ├── auth.py            # HMAC-signed guest sessions
│   │   ├── config.py · db.py · llm.py · models.py
│   │   ├── agent/             # tool-calling loop, tools, two-tier memory
│   │   ├── search/engine.py   # BM25 + vector + weighted RRF + rerank + match reasons
│   │   ├── ingestion/         # ATS sources and incremental sync
│   │   └── resume/parser.py   # PDF -> CandidateProfile
│   ├── evals/                 # retrieval, agent and latency benchmarks (+ JSON results)
│   ├── tests/test_core.py
│   ├── Dockerfile · pyproject.toml · uv.lock
├── frontend/                  # React + TS + Vite UI
├── .github/workflows/         # evals.yml (CI), sync.yml (6h cron)
├── docker-compose.yml
└── render.yaml
```

## API Reference

Full interactive docs: [`/docs`](https://internpulse-tdqw.onrender.com/docs). User-scoped routes need `Authorization: Bearer <token>` from `POST /api/session`.

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check |
| `GET` | `/api/stats` | Corpus stats (active job count, last sync) |
| `POST` | `/api/session` | Create a guest session, returns `user_id` + signed `token` |
| `POST` | `/api/search` | Hybrid search with filters and personalization |
| `GET` | `/api/jobs/{job_id}` | Full job details |
| `POST` | `/api/interactions` | Save or dismiss a job |
| `GET` | `/api/users/{user_id}` | User profile and preferences |
| `POST` | `/api/users/{user_id}/resume` | Upload a PDF resume |
| `POST` | `/api/agent/chat` | Chat with the agent (Server-Sent Events stream) |
| `POST` | `/api/sync` | Trigger a sync (needs `X-Sync-Token`; disabled if `SYNC_TOKEN` is empty) |

---

## Running Locally

**Prerequisites:** Python 3.11+ with [`uv`](https://docs.astral.sh/uv/), Node 18+, a Postgres database with `pgvector` (a free [Neon](https://neon.tech) project works), and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
# 1. Backend
cd backend && cp .env.example .env      # fill in DATABASE_URL, GEMINI_API_KEY, SESSION_SECRET
uv sync --extra dev
uv run python -m app.ingestion.sync --max-per-board 35   # first load of jobs
uv run uvicorn app.main:app --reload --port 8000

# 2. Frontend (new terminal)
cd frontend && cp .env.example .env     # VITE_API_URL=http://localhost:8000
npm install && npm run dev               # http://localhost:5173
```

Or run the backend with Docker: `docker compose up --build`.

### Environment Variables (`backend/.env`)

| Variable | Required | Purpose |
| :--- | :---: | :--- |
| `DATABASE_URL` | ✅ | Postgres connection string (needs `pgvector`) |
| `GEMINI_API_KEY` | ✅ | Chat, tool calling and embeddings |
| `SESSION_SECRET` | ✅ in prod | Signs guest tokens. If empty, a random one is used and sessions reset on restart |
| `COHERE_API_KEY` | – | Enables the rerank search mode |
| `SYNC_TOKEN` | – | Enables `POST /api/sync` |
| `CORS_ORIGINS` | – | Comma-separated allowed frontend origins |
| `GEMINI_CHAT_MODEL` / `GEMINI_EMBED_MODEL` / `EMBEDDING_DIM` | – | Model overrides (defaults in `.env.example`) |

## Testing & Evals

```bash
cd backend
uv run pytest tests/ -v                  # unit tests (no network; LLM is mocked)
uv run python -m evals.eval_retrieval    # retrieval benchmark (needs DB + Gemini key)
uv run python -m evals.eval_agent        # agent / memory / extraction evals
uv run python -m evals.bench_latency     # latency benchmark against the deployed API
```

## Deployment

* **Backend:** Render Blueprint from [`render.yaml`](render.yaml) (Docker, `/health` check, `SESSION_SECRET` auto-generated). Set `DATABASE_URL`, `GEMINI_API_KEY`, `CORS_ORIGINS` and optionally `COHERE_API_KEY` in the Render dashboard.
* **Frontend:** Vercel with `frontend/` as root and `VITE_API_URL` pointing at the backend.
* **Sync cron:** add `DATABASE_URL` and `GEMINI_API_KEY` as GitHub Actions secrets so [`sync.yml`](.github/workflows/sync.yml) can refresh jobs every 6 hours.
