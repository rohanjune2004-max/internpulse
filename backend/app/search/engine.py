import asyncio
import logging
import math
import time
from typing import Any

import cohere

from app.config import get_settings
from app.db import get_conn
from app.llm import embed_query
from app.models import JobCard, JobDetail, SearchRequest, SearchResponse

logger = logging.getLogger(__name__)

RRF_K = 60


def _to_float_list(vec: Any) -> list[float] | None:
    if vec is None:
        return None
    if hasattr(vec, "to_list"):
        return vec.to_list()
    if hasattr(vec, "tolist"):
        return vec.tolist()
    return list(vec)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _build_filter_sql(req: SearchRequest, excluded_companies: list[str], dismissed_ids: set[int]) -> tuple[str, list[Any]]:
    clauses = ["is_active = TRUE"]
    params: list[Any] = []

    if req.role_level and req.role_level != "all":
        clauses.append("role_level = %s")
        params.append(req.role_level)
    if req.remote_only:
        clauses.append("is_remote = TRUE")
    if req.location:
        clauses.append(
            "(location ILIKE %s OR (is_remote = TRUE AND (location ILIKE '%%global%%' OR location ILIKE '%%anywhere%%' OR location ILIKE '%%worldwide%%' OR location ILIKE %s)))"
        )
        params.append(f"%{req.location}%")
        params.append(f"%{req.location}%")
    if excluded_companies:
        clauses.append("NOT (LOWER(company) = ANY(%s))")
        params.append([c.lower() for c in excluded_companies])
    if dismissed_ids:
        clauses.append("NOT (id = ANY(%s))")
        params.append(list(dismissed_ids))

    return " AND ".join(clauses), params


async def _load_user_personalization(user_id: str | None) -> dict[str, Any]:
    if not user_id:
        return {
            "profile_embedding": None,
            "excluded_companies": [],
            "saved_embeddings": [],
            "dismissed_ids": set(),
            "dismissed_embeddings": [],
        }

    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT profile_embedding, preferences_json FROM users WHERE user_id = %s",
                (user_id,),
            )
            urow = await cur.fetchone()
            profile_emb = _to_float_list(urow[0]) if urow and urow[0] is not None else None
            prefs = (urow[1] or {}) if urow else {}
            excluded_companies = prefs.get("excluded_companies") or []

            await cur.execute(
                """
                SELECT ui.action, ui.job_id, j.embedding
                FROM user_interactions ui
                JOIN jobs j ON j.id = ui.job_id
                WHERE ui.user_id = %s AND ui.action IN ('save', 'dismiss')
                ORDER BY ui.created_at DESC
                LIMIT 50
                """,
                (user_id,),
            )
            saved_embs: list[list[float]] = []
            dismissed_ids: set[int] = set()
            dismissed_embs: list[list[float]] = []
            for action, job_id, emb in await cur.fetchall():
                emb_list = _to_float_list(emb)
                if action == "save" and emb_list is not None:
                    saved_embs.append(emb_list)
                elif action == "dismiss":
                    dismissed_ids.add(job_id)
                    if emb_list is not None:
                        dismissed_embs.append(emb_list)

    return {
        "profile_embedding": profile_emb,
        "excluded_companies": excluded_companies,
        "saved_embeddings": saved_embs[:10],
        "dismissed_ids": dismissed_ids,
        "dismissed_embeddings": dismissed_embs[:10],
    }


async def _cohere_rerank(query: str, docs: list[str], top_n: int) -> dict[int, float] | None:
    """
    Stage-2 cross-encoder neural reranking via Cohere.
    Returns mapping of doc index -> relevance score in [0, 1], or None if unavailable.
    """
    settings = get_settings()
    if not settings.cohere_api_key or not docs:
        return None
    try:
        client = cohere.ClientV2(api_key=settings.cohere_api_key)
        res = await asyncio.to_thread(
            client.rerank,
            model="rerank-v3.5",
            query=query,
            documents=docs,
            top_n=min(top_n, len(docs)),
        )
        return {r.index: float(r.relevance_score) for r in res.results}
    except Exception as exc:
        logger.warning("Cohere rerank failed, falling back to RRF: %s", exc)
        return None


async def search_jobs(req: SearchRequest) -> SearchResponse:
    """
    Two-stage retrieval & ranking pipeline:
      Stage 1: Postgres BM25/FTS (tsvector) + pgvector HNSW cosine search -> Reciprocal Rank Fusion (RRF)
      Stage 2: Cross-encoder neural reranking (Cohere) + User Personalization (resume profile + saves/dismissals)
    Supports 'bm25', 'vector', 'hybrid', and 'hybrid_rerank' modes for apples-to-apples evaluation.
    """
    t0 = time.perf_counter()
    user_ctx = await _load_user_personalization(req.user_id)
    where_sql, filter_params = _build_filter_sql(
        req,
        excluded_companies=user_ctx["excluded_companies"],
        dismissed_ids=user_ctx["dismissed_ids"],
    )

    candidate_pool = max(40, req.limit * 3)
    bm25_ranks: dict[int, int] = {}
    vec_ranks: dict[int, int] = {}
    vec_sims: dict[int, float] = {}
    row_map: dict[int, dict[str, Any]] = {}

    need_embeddings = bool(
        user_ctx["profile_embedding"]
        or user_ctx["saved_embeddings"]
        or user_ctx["dismissed_embeddings"]
    )
    emb_col = "embedding" if need_embeddings else "NULL::vector AS embedding"

    async def _run_bm25():
        if req.mode not in ("bm25", "hybrid", "hybrid_rerank"):
            return []
        async with get_conn() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"""
                    SELECT id, source, company, title, location, is_remote, role_level, url,
                           structured_reqs, first_seen_at, last_seen_at, LEFT(description_text, 1200), {emb_col},
                           ts_rank_cd(search_vector, websearch_to_tsquery('english', %s)) AS bm25_score
                    FROM jobs
                    WHERE {where_sql}
                      AND search_vector @@ websearch_to_tsquery('english', %s)
                    ORDER BY bm25_score DESC
                    LIMIT %s
                    """,
                    [req.query, *filter_params, req.query, candidate_pool],
                )
                return await cur.fetchall()

    async def _run_vector():
        if req.mode not in ("vector", "hybrid", "hybrid_rerank"):
            return []
        query_vec = await embed_query(req.query)
        async with get_conn() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"""
                    SELECT id, source, company, title, location, is_remote, role_level, url,
                           structured_reqs, first_seen_at, last_seen_at, LEFT(description_text, 1200), {emb_col},
                           1 - (embedding <=> %s::vector) AS cosine_sim
                    FROM jobs
                    WHERE {where_sql}
                      AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    [query_vec, *filter_params, query_vec, candidate_pool],
                )
                return await cur.fetchall()

    # Run Stage 1A (BM25) and Stage 1B (Vector HNSW) concurrently for minimal latency
    bm25_rows, vec_rows = await asyncio.gather(_run_bm25(), _run_vector())

    for rank_idx, row in enumerate(bm25_rows, start=1):
        jid = row[0]
        bm25_ranks[jid] = rank_idx
        row_map[jid] = _unpack_job_row(row)

    for rank_idx, row in enumerate(vec_rows, start=1):
        jid = row[0]
        vec_ranks[jid] = rank_idx
        vec_sims[jid] = float(row[13])
        if jid not in row_map:
            row_map[jid] = _unpack_job_row(row)

    # Stage 1C: Candidate Scoring (mode-specific)
    scored: list[tuple[int, float, dict[str, float]]] = []
    for jid in row_map:
        if req.mode == "bm25":
            base = 1.0 / (RRF_K + bm25_ranks[jid])
            breakdown = {"bm25_rank": float(bm25_ranks[jid]), "base": round(base, 5)}
        elif req.mode == "vector":
            base = vec_sims.get(jid, 0.0)
            breakdown = {"cosine_sim": round(base, 4), "base": round(base, 4)}
        else:
            rrf = 0.0
            if jid in bm25_ranks:
                rrf += 1.0 / (RRF_K + bm25_ranks[jid])
            if jid in vec_ranks:
                rrf += 1.0 / (RRF_K + vec_ranks[jid])
            base = rrf
            breakdown = {
                "bm25_rank": float(bm25_ranks.get(jid, 0)),
                "vec_rank": float(vec_ranks.get(jid, 0)),
                "rrf": round(rrf, 5),
            }
        scored.append((jid, base, breakdown))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_candidates = scored[:25]

    # Stage 2A: Neural Cross-Encoder Reranking (when mode == 'hybrid_rerank')
    if req.mode == "hybrid_rerank" and top_candidates:
        rerank_docs = [
            f"{row_map[jid]['title']} at {row_map[jid]['company']} ({row_map[jid]['location']}). "
            f"Skills: {', '.join(row_map[jid]['skills'])}. "
            f"{row_map[jid]['description_text'][:1200]}"
            for jid, _, _ in top_candidates
        ]
        rerank_scores = await _cohere_rerank(req.query, rerank_docs, top_n=len(top_candidates))
        if rerank_scores is not None:
            new_candidates = []
            for idx, (jid, base, breakdown) in enumerate(top_candidates):
                rscore = rerank_scores.get(idx, 0.0)
                breakdown["rerank"] = round(rscore, 4)
                new_candidates.append((jid, rscore, breakdown))
            top_candidates = new_candidates

    # Stage 2B: Personalization (Resume profile similarity + Save/Dismiss feedback)
    final_ranked: list[tuple[int, float, dict[str, float]]] = []
    max_base = max((s for _, s, _ in top_candidates), default=1.0) or 1.0

    for jid, base, breakdown in top_candidates:
        norm_base = base / max_base if req.mode in ("bm25", "hybrid") else base
        job_emb = row_map[jid]["embedding"]
        personalization = 0.0

        if job_emb is not None:
            if user_ctx["profile_embedding"] is not None:
                prof_sim = _cosine_sim(job_emb, user_ctx["profile_embedding"])
                personalization += 0.15 * prof_sim
                breakdown["profile_match"] = round(prof_sim, 4)

            if user_ctx["saved_embeddings"]:
                save_sim = sum(_cosine_sim(job_emb, se) for se in user_ctx["saved_embeddings"]) / len(
                    user_ctx["saved_embeddings"]
                )
                personalization += 0.10 * save_sim
                breakdown["save_affinity"] = round(save_sim, 4)

            if user_ctx["dismissed_embeddings"]:
                dism_sim = sum(_cosine_sim(job_emb, de) for de in user_ctx["dismissed_embeddings"]) / len(
                    user_ctx["dismissed_embeddings"]
                )
                personalization -= 0.08 * dism_sim
                breakdown["dismiss_penalty"] = round(-0.08 * dism_sim, 4)

        final_score = norm_base + personalization
        breakdown["final"] = round(final_score, 4)
        final_ranked.append((jid, final_score, breakdown))

    final_ranked.sort(key=lambda x: x[1], reverse=True)
    top_final = final_ranked[: req.limit]

    results = [
        JobCard(
            id=row_map[jid]["id"],
            source=row_map[jid]["source"],
            company=row_map[jid]["company"],
            title=row_map[jid]["title"],
            location=row_map[jid]["location"],
            is_remote=row_map[jid]["is_remote"],
            role_level=row_map[jid]["role_level"],
            url=row_map[jid]["url"],
            summary=row_map[jid]["summary"],
            skills=row_map[jid]["skills"],
            score=round(score, 4),
            score_breakdown=breakdown,
            first_seen_at=row_map[jid]["first_seen_at"],
            last_seen_at=row_map[jid]["last_seen_at"],
        )
        for jid, score, breakdown in top_final
    ]

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return SearchResponse(
        query=req.query,
        mode=req.mode,
        latency_ms=latency_ms,
        total_returned=len(results),
        results=results,
    )


async def get_job_by_id(job_id: int) -> JobDetail | None:
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, source, company, title, location, is_remote, role_level, url,
                       structured_reqs, first_seen_at, last_seen_at, description_text, embedding
                FROM jobs WHERE id = %s
                """,
                (job_id,),
            )
            row = await cur.fetchone()
            if not row:
                return None
            data = _unpack_job_row(row)
            return JobDetail(
                id=data["id"],
                source=data["source"],
                company=data["company"],
                title=data["title"],
                location=data["location"],
                is_remote=data["is_remote"],
                role_level=data["role_level"],
                url=data["url"],
                summary=data["summary"],
                skills=data["skills"],
                description_text=data["description_text"],
                structured_reqs=data["structured_reqs"],
                first_seen_at=data["first_seen_at"],
                last_seen_at=data["last_seen_at"],
            )


def _unpack_job_row(row) -> dict[str, Any]:
    reqs = row[8] or {}
    return {
        "id": row[0],
        "source": row[1],
        "company": row[2],
        "title": row[3],
        "location": row[4],
        "is_remote": row[5],
        "role_level": row[6],
        "url": row[7],
        "structured_reqs": reqs,
        "summary": reqs.get("summary") or (row[11][:240].replace("\n", " ").strip()),
        "skills": reqs.get("skills") or [],
        "first_seen_at": row[9],
        "last_seen_at": row[10],
        "description_text": row[11],
        "embedding": _to_float_list(row[12]),
    }
