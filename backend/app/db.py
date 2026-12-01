from contextlib import asynccontextmanager
import psycopg
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings

_pool: AsyncConnectionPool | None = None


SCHEMA_SQL = """
-- Enable pgvector extension for dense vector similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Live Jobs Index (constantly updated by incremental sync worker)
CREATE TABLE IF NOT EXISTS jobs (
    id SERIAL PRIMARY KEY,
    source TEXT NOT NULL,                  -- 'greenhouse' | 'lever' | 'ashby'
    source_job_id TEXT NOT NULL,           -- External unique ID from ATS
    company TEXT NOT NULL,
    title TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT 'Unknown',
    is_remote BOOLEAN NOT NULL DEFAULT FALSE,
    role_level TEXT NOT NULL DEFAULT 'unknown', -- 'internship' | 'new_grad' | 'junior' | 'mid_senior' | 'unknown'
    url TEXT NOT NULL,
    description_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,            -- SHA-256 hash to skip re-embedding unchanged postings
    structured_reqs JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768),                 -- Dense semantic embedding
    -- Generated Postgres full-text search column (weighted: title > company > location > body)
    search_vector tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(company, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(location, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(description_text, '')), 'C')
    ) STORED,
    is_active BOOLEAN NOT NULL DEFAULT TRUE, -- Soft-delete (tombstone) when removed from ATS
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source, source_job_id)
);

-- Indexes for fast hybrid retrieval (BM25/FTS + HNSW Cosine Vector + Metadata Filters)
CREATE INDEX IF NOT EXISTS idx_jobs_search_vector ON jobs USING GIN (search_vector);
CREATE INDEX IF NOT EXISTS idx_jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_jobs_active_role ON jobs (is_active, role_level);
CREATE INDEX IF NOT EXISTS idx_jobs_company ON jobs (company);

-- 2. Users (Zero-login guest session IDs + parsed resume profile + persistent preferences)
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    profile_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    preferences_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    profile_embedding vector(768),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. User Interactions (Drives personalization ranking boost/penalty)
CREATE TABLE IF NOT EXISTS user_interactions (
    id SERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    action TEXT NOT NULL CHECK (action IN ('save', 'dismiss', 'view', 'apply')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, job_id, action)
);

CREATE INDEX IF NOT EXISTS idx_interactions_user ON user_interactions (user_id, action);

-- 4. Agent Conversations & Messages (Short-term memory + tool audit trail)
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    summary TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content TEXT NOT NULL,
    tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages (conversation_id, created_at);

-- 5. Episodic Memory (Long-term semantic facts recalled across sessions)
CREATE TABLE IF NOT EXISTS user_memories (
    id SERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    fact TEXT NOT NULL,
    embedding vector(768),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_user_memories_user ON user_memories (user_id);

-- 6. Sync Run Audit Log (Observability for constantly changing jobs index)
CREATE TABLE IF NOT EXISTS sync_runs (
    id SERIAL PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    total_fetched INTEGER NOT NULL DEFAULT 0,
    inserted INTEGER NOT NULL DEFAULT 0,
    updated INTEGER NOT NULL DEFAULT 0,
    deactivated INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running',
    error_message TEXT
);
"""


async def _configure_connection(conn) -> None:
    """Register pgvector type adapter on every connection in the pool."""
    await register_vector_async(conn)


async def init_db_pool() -> AsyncConnectionPool:
    global _pool
    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set. Add it to backend/.env")

    # Ensure pgvector extension exists BEFORE pool connections try to register the vector type
    async with await psycopg.AsyncConnection.connect(settings.database_url) as bootstrap_conn:
        async with bootstrap_conn.cursor() as cur:
            await cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        await bootstrap_conn.commit()

    _pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=10,
        max_idle=60,
        open=False,
        configure=_configure_connection,
        check=AsyncConnectionPool.check_connection,
    )
    await _pool.open()
    return _pool


async def close_db_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


@asynccontextmanager
async def get_conn():
    if _pool is None:
        raise RuntimeError("Database pool is not initialized")
    async with _pool.connection() as conn:
        yield conn


async def init_schema() -> None:
    """Idempotently create all tables, extensions, and indexes."""
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(SCHEMA_SQL)
        await conn.commit()
