# InternPulse — AI Off-Campus Internship & Startup Job Agent

🚀 **Live Demo:** [https://internpulse-xi.vercel.app](https://internpulse-xi.vercel.app/)  
📡 **Live API Docs (FastAPI Swagger):** [https://internpulse-tdqw.onrender.com/docs](https://internpulse-tdqw.onrender.com/docs)

An end-to-end **AI career discovery & personalized job-matching agent** built for students and early-career engineers. InternPulse continuously ingests live tech and internship postings from **34 verified Greenhouse, Lever, and Ashby boards**, serves **two-stage hybrid semantic search + neural reranking + user personalization** over PostgreSQL (`pgvector`), and powers a **stateful native tool-calling agent** with persistent two-tier memory and automated CI evaluations.

---

## Architecture

```mermaid
flowchart LR
    ATS["Live ATS APIs\n(Greenhouse · Lever · Ashby)"] -->|"Incremental Sync\nSHA-256 hash diff + Tombstoning"| PG[("PostgreSQL + pgvector\njobs · users · interactions\nconversations · user_memories")]
    UI["React + TypeScript UI\n(Zero-login guest sessions)"] -->|"POST /api/search"| Search["2-Stage Search Engine\n1. Concurrent BM25 + HNSW Vector (RRF)\n2. Cohere Rerank v3.5 + Personalization"]
    UI -->|"POST /api/agent/chat (SSE)"| Agent["Native Gemini Tool-Calling Agent\nsearch_jobs · get_job_details\nsave_or_dismiss · compare_to_resume\nremember_preference"]
    UI -->|"POST /api/users/:id/resume"| Resume["PDF Parser + Pydantic\nStructured Extraction w/ Retry"]
    Search <--> PG
    Agent <--> Search
    Agent <--> PG
    Resume --> PG
```

---

## Key Engineering Highlights

* **Constantly Changing Index (Incremental Sync + Tombstoning):** Pulls live postings from 34 verified public ATS APIs (Razorpay, CRED, Meesho, Stripe, Figma, Vercel, Anthropic, Databricks, Notion, Linear, Ramp, Perplexity, Supabase, etc.). Uses **SHA-256 `content_hash` diffing** to skip unchanged postings (0 embedding API calls), re-embed edits, and **soft-delete (`is_active = FALSE`)** closed roles *only* for boards whose fetch succeeded. Automated every 6 hours via GitHub Actions.
* **Single-Store Hybrid Search + Personalization (`PostgreSQL` + `pgvector`):** Runs weighted full-text search (`tsvector` + GIN) and dense 768-dim cosine search (`pgvector` HNSW) **concurrently** via `asyncio.gather`, fuses results with **Reciprocal Rank Fusion (RRF)**, reranks top-25 candidates via **Cohere Rerank v3.5**, and blends in **resume profile cosine similarity + save/dismiss interaction affinity**.
* **Native Tool-Calling Agent (No Heavy Frameworks):** Implemented directly against `google-genai` function declarations with deterministic tool execution, hard HTTP timeouts, automatic model fallback (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.8-flash`), and live **SSE streaming** of tool-call traces.
* **Two-Tier Persistent Memory:** Combines a Postgres short-term conversation window, structured long-term preferences (`preferences_json`), and **embedded episodic facts** (`user_memories`) recalled per turn via `pgvector` cosine search.
* **Strict Pydantic Structured Outputs:** Resume PDFs → `CandidateProfile` and job descriptions → `StructuredJobRequirements` validated through Pydantic with automatic error-feedback retry on schema violations.

---

## Real Measured Evaluation Results

All benchmarks below were run directly against **382 live startup roles** indexed in Neon PostgreSQL (`pgvector`) — **zero synthetic/fabricated metrics**.

### 1. Retrieval & Ranking Benchmark (`backend/evals/eval_retrieval.py`)
Evaluated across **20 early-career & engineering queries** with pooled-ideal `NDCG@10` strictly in `[0, 1]`:

| Search Mode | Hit@10 | Top-3 Strong Match | MRR@10 | NDCG@10 | Mean Latency* | P95 Latency* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 Only** (Postgres FTS) | `0.850` | `0.500` | `0.800` | `0.466` | `1565 ms` | `2154 ms` |
| **Vector Only** (`pgvector` HNSW) | `1.000` | `0.750` | `1.000` | `0.864` | `2069 ms` | `2362 ms` |
| **Hybrid (BM25 + Vector RRF)** | `1.000` | **`0.800`** | `0.950` | `0.804` | `1810 ms` | `2635 ms` |
| **Hybrid + Cohere Rerank v3.5** | `1.000` | **`0.800`** | `0.942` | `0.827` | `2680 ms` | `3134 ms` |

*\*Measured cross-region from India to Neon `us-east-2`; co-locating backend + Neon in `us-east-2` removes ~400ms WAN RTT per round-trip.*

**Key Takeaways & Measured v1 → v2 Iterations:**
1. **Semantic vs. Keyword Retrieval:** Adding `pgvector` embeddings improved `Hit@10` from `0.850 → 1.000`, `Top-3 Strong Match` from `0.500 → 0.800` (**+60% relative**), and `NDCG@10` from `0.466 → 0.864` (**+85% relative**).
2. **Neural Reranking Tradeoff:** Cohere Rerank v3.5 improved Hybrid RRF `NDCG@10` from `0.804 → 0.827` while holding `Top-3 Strong Match` at `0.800`, at a measured `+870ms` latency cost.
3. **v1 → v2 Latency Optimization:** v1 fetched full 12KB job descriptions and 768-float embeddings sequentially on every query (`Vector` p95: `3393 ms`). Pruning Stage-1 SQL payloads (`LEFT(description_text, 1200)` + conditional `embedding` fetch) and parallelizing BM25 + Vector via `asyncio.gather` cut `Vector` p95 latency by **30.4%** (`3393 ms → 2362 ms`).
4. **Equal-Weight RRF Finding:** Equal 1:1 RRF slightly trailed pure Vector on `NDCG@10` (`0.804` vs `0.864`) because Postgres `websearch_to_tsquery` uses strict AND semantics that occasionally down-rank partial synonym matches; weighted RRF (`0.35 BM25 + 0.65 Vector`) is the next planned tuning step.

### 2. LLM Agent & Structured Output Evals (`backend/evals/eval_agent.py`)

| Metric | Measured Score |
| :--- | :---: |
| **Tool-Selection Accuracy** | **`100%`** (5 / 5 scenarios) |
| **Groundedness (Zero Hallucinated Job IDs)** | **`100%`** (0 hallucinated `[#ID]` citations) |
| **Cross-Session Memory Persistence** | **`PASS`** (persisted & recalled from Postgres) |
| **Pydantic Schema Adherence** | **`100%`** (`1.0` avg attempts) |

---

## Real Production Lessons Solved

* **Neon `pgvector` Bootstrap Ordering:** Running `CREATE EXTENSION IF NOT EXISTS vector` on a dedicated bootstrap connection *before* opening `AsyncConnectionPool(configure=register_vector_async)` prevents startup failures on fresh databases.
* **Serverless Postgres TLS Drops:** Enabled `AsyncConnectionPool.check_connection` + `max_idle=60` to transparently recycle idle Neon serverless pooler sockets.
* **Free-Tier Embedding Rate Limits (30k TPM):** Switched ingestion to high-signal compact embedding payloads (~850 chars), chunked Postgres commits (25 jobs/batch), and `retryDelay`-aware 429 backoff so syncs are resumable and never lose progress.
* **LLM Latency Spikes & Timeouts:** Added hard 28s timeouts + automatic multi-model fallback across Gemini Flash variants so transient 503/504 errors never hang user requests or hold open DB transactions.

---

## Running Locally

### Backend
```bash
cd backend
cp .env.example .env   # Add DATABASE_URL, GEMINI_API_KEY, optional COHERE_API_KEY
uv sync --extra dev
uv run python -m app.ingestion.sync --max-per-board 12
uv run uvicorn app.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Run Tests & Evals
```bash
cd backend
uv run pytest tests/ -v
uv run python -m evals.eval_retrieval
uv run python -m evals.eval_agent
```

### Docker
```bash
docker compose up --build
```
