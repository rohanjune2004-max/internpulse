import hmac
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.auth import new_session, require_user
from app.agent.loop import stream_agent_turn
from app.agent.memory import ensure_user, load_user_state
from app.config import get_settings
from app.db import close_db_pool, get_conn, init_db_pool, init_schema
from app.ingestion.sync import run_incremental_sync
from app.models import ChatRequest, InteractionRequest, JobDetail, SearchRequest, SearchResponse
from app.resume.parser import parse_and_store_resume
from app.search.engine import get_job_by_id, search_jobs

settings = get_settings()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.database_url:
        await init_db_pool()
        await init_schema()
    yield
    await close_db_pool()


app = FastAPI(
    title="InternPulse API",
    description="AI Off-Campus Internship & Startup Job Agent with Hybrid Search, Reranking, Memory & Evals",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "service": "InternPulse API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health_check():
    db_status = "not_configured"
    active_jobs = 0
    if settings.database_url:
        try:
            async with get_conn() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT COUNT(*) FROM jobs WHERE is_active = TRUE")
                    row = await cur.fetchone()
                    active_jobs = row[0] if row else 0
            db_status = "connected"
        except Exception as exc:
            logger.warning("Health check DB error: %s", exc)
            db_status = "error"

    return {
        "status": "ok",
        "database": db_status,
        "active_jobs": active_jobs,
        "reranker_enabled": bool(settings.cohere_api_key),
    }


@app.get("/api/stats")
async def get_stats():
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE is_active = TRUE) AS active_jobs,
                    COUNT(*) FILTER (WHERE is_active = FALSE) AS closed_jobs,
                    COUNT(*) FILTER (WHERE is_active = TRUE AND role_level = 'internship') AS internships,
                    COUNT(*) FILTER (WHERE is_active = TRUE AND role_level IN ('new_grad', 'junior')) AS early_career,
                    COUNT(DISTINCT company) FILTER (WHERE is_active = TRUE) AS companies
                FROM jobs
                """
            )
            r = await cur.fetchone()
            await cur.execute(
                """
                SELECT id, started_at, finished_at, total_fetched, inserted, updated, deactivated, status
                FROM sync_runs
                ORDER BY id DESC
                LIMIT 1
                """
            )
            sr = await cur.fetchone()

    last_sync = None
    if sr:
        last_sync = {
            "id": sr[0],
            "started_at": sr[1].isoformat() if sr[1] else None,
            "finished_at": sr[2].isoformat() if sr[2] else None,
            "total_fetched": sr[3],
            "inserted": sr[4],
            "updated": sr[5],
            "deactivated": sr[6],
            "status": sr[7],
        }

    return {
        "active_jobs": r[0] or 0,
        "closed_jobs": r[1] or 0,
        "internships": r[2] or 0,
        "early_career": r[3] or 0,
        "companies": r[4] or 0,
        "last_sync": last_sync,
    }


@app.post("/api/sync")
async def trigger_sync(
    max_per_board: int = Query(35, ge=1, le=100),
    llm_enrich_limit: int = Query(20, ge=0, le=30),
    x_sync_token: str | None = Header(None),
):
    # Disabled unless SYNC_TOKEN is configured (the GitHub Action runs the CLI, not this route)
    expected = settings.sync_token
    if not expected or not hmac.compare_digest((x_sync_token or "").encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="Forbidden")
    return await run_incremental_sync(
        max_jobs_per_board=max_per_board,
        llm_enrich_limit=llm_enrich_limit,
    )


@app.post("/api/session")
async def create_session():
    return new_session()


@app.post("/api/search", response_model=SearchResponse)
async def api_search_jobs(req: SearchRequest, authorization: str | None = Header(None)):
    if req.user_id:
        require_user(req.user_id, authorization)
    return await search_jobs(req)


@app.get("/api/jobs/{job_id}", response_model=JobDetail)
async def api_get_job(job_id: int):
    job = await get_job_by_id(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/interactions")
async def record_interaction(req: InteractionRequest, authorization: str | None = Header(None)):
    require_user(req.user_id, authorization)
    await ensure_user(req.user_id)
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            # Keep save and dismiss mutually exclusive so personalization signals never conflict
            if req.action == "save":
                await cur.execute(
                    "DELETE FROM user_interactions WHERE user_id = %s AND job_id = %s AND action = 'dismiss'",
                    (req.user_id, req.job_id),
                )
            elif req.action == "dismiss":
                await cur.execute(
                    "DELETE FROM user_interactions WHERE user_id = %s AND job_id = %s AND action = 'save'",
                    (req.user_id, req.job_id),
                )
            await cur.execute(
                """
                INSERT INTO user_interactions (user_id, job_id, action)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id, job_id, action) DO NOTHING
                """,
                (req.user_id, req.job_id, req.action),
            )
        await conn.commit()
    return {"status": "ok"}


@app.get("/api/users/{user_id}")
async def get_user(user_id: str, authorization: str | None = Header(None)):
    require_user(user_id, authorization)
    return await load_user_state(user_id)


@app.post("/api/users/{user_id}/resume")
async def upload_resume(
    user_id: str, file: UploadFile = File(...), authorization: str | None = Header(None)
):
    require_user(user_id, authorization)
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    pdf_bytes = await file.read()
    if len(pdf_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="PDF must be under 5MB.")
    try:
        profile, attempts = await parse_and_store_resume(user_id, pdf_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"profile": profile.model_dump(), "validation_attempts": attempts}


@app.post("/api/agent/chat")
async def agent_chat(req: ChatRequest, authorization: str | None = Header(None)):
    require_user(req.user_id, authorization)
    async def event_stream():
        try:
            async for evt in stream_agent_turn(
                user_id=req.user_id,
                message=req.message,
                conversation_id=req.conversation_id,
            ):
                yield f"data: {json.dumps(evt)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
