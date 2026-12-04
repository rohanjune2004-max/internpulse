# InternPulse — AI Off-Campus Internship & Startup Job Agent

🚀 **Live Demo:** [https://internpulse-xi.vercel.app](https://internpulse-xi.vercel.app/)  
📡 **Live API Docs (FastAPI Swagger):** [https://internpulse-tdqw.onrender.com/docs](https://internpulse-tdqw.onrender.com/docs)

An end-to-end **AI career discovery & personalized job-matching agent** built for students and early-career engineers. InternPulse continuously ingests live tech and internship postings from **34 verified Greenhouse, Lever, and Ashby boards** (**988+ active jobs**), serves **two-stage hybrid semantic search + personalization + grounded match reasons** over PostgreSQL (`pgvector`), and powers a **stateful native tool-calling agent** with persistent two-tier memory and automated evaluations.

---

## Architecture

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

### 1. Whole-Corpus Retrieval Benchmark (`backend/evals/eval_retrieval.py`)

Evaluated across **20 engineering & early-career queries** against the **entire live corpus of 988 active jobs** using **deterministic word-boundary (`\b...\b`) heuristic relevance labels (0–3)**. Ideal DCG@10 and `Recall@10` are computed over **all 988 active jobs** (not pooled from only the 4 systems), and `StrongHit@10` / `MRR@10` require **grade 3** to prevent metric saturation.

| Search Mode | StrongHit@10 (g3) | Recall@10 (g3) | MRR@10 (g3) | Whole-Corpus NDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| **Fair OR-BM25** (`to_tsquery` + `ts_rank_cd`) | `0.895` | `0.368` | `0.512` | `0.561` |
| **Vector Only** (`pgvector` HNSW) | `1.000` | `0.550` | `0.867` | `0.773` |
| **Weighted Hybrid RRF (`0.35 BM25 + 0.65 Vector`)** | **`1.000`** | **`0.583`** | **`0.895`** | **`0.788`** |
| **Weighted Hybrid + Cohere Rerank v3.5** | `0.947` | `0.544` | `0.798` | `0.754` |

**Measured v1 → v2 → v3 Iterations:**
1. **Eliminated AND-BM25 Strawman & Equal-RRF Drag:** Replacing `websearch_to_tsquery` (strict AND) with OR-style `to_tsquery` raised BM25 fairness (`NDCG@10: 0.466 → 0.561`), and tuning **Weighted RRF (`0.35 / 0.65`)** lifted Hybrid above **both** BM25 (**+58% Recall@10**, **+75% MRR@10**, **+40% NDCG@10**) and pure Vector on every single quality metric (`Recall@10: 0.550 → 0.583`, `MRR@10: 0.867 → 0.895`, `NDCG@10: 0.773 → 0.788`).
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
| **Messy Resume Structured Extraction (6 noisy resumes)** | **`100%` strict field pass (6/6)** *(exact `graduation_year` incl. `null` + all hand-labeled skills; `1.0` avg attempts)* |
| **Deterministic CI Suite (`.github/workflows/evals.yml`)** | **`13/13` passing on every push** *(OR-tsquery, `\b` grader, non-vacuous citation check, SQL filter, mocked-LLM Pydantic retry)* |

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

## Running Locally

```bash
# Backend
cd backend && cp .env.example .env
uv sync --extra dev
uv run pytest tests/ -v
uv run uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend && npm install && npm run dev
```
