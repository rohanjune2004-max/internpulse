import asyncio
import logging
import math
import re
import time
from typing import Any

import cohere

from app.config import get_settings
from app.db import get_conn
from app.llm import embed_query
from app.models import JobCard, JobDetail, SearchRequest, SearchResponse

logger = logging.getLogger(__name__)

RRF_K = 60
BM25_RRF_WEIGHT = 0.35
VECTOR_RRF_WEIGHT = 0.65

STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "in", "on", "at", "to", "of", "with",
    "by", "from", "as", "is", "are", "be", "me", "my", "i", "find", "show",
    "looking", "want", "need", "role", "roles", "job", "jobs", "position",
    "positions", "opening", "openings", "available", "right", "now", "please",
}


def build_or_tsquery(query: str) -> str:
    """
    Build a safe Postgres OR-style tsquery (e.g. 'python | backend | intern')
    so multi-word natural-language queries are ranked fairly by ts_rank_cd
    instead of failing whenever a single term is absent.
    """
    raw_tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
    tokens = [t for t in raw_tokens if len(t) >= 2 and t not in STOPWORDS]
    if not tokens:
        tokens = [t for t in raw_tokens if t]
    deduped = list(dict.fromkeys(tokens))[:12]
    return " | ".join(deduped)


# Region/city aliases, matched as whole words against the free-text ATS location
LOCATION_ALIASES = {
    "india": r"india|bengaluru|bangalore|hyderabad|pune|mumbai|delhi|gurugram|gurgaon|noida|chennai",
    "united states": r"united states|usa|us|u\.s|san francisco|new york|seattle|boston|austin|chicago|palo alto|"
                     r"mountain view|denver|pittsburgh|atlanta|washington",
    "europe": r"europe|emea|united kingdom|uk|london|dublin|ireland|paris|france|berlin|germany|amsterdam|"
              r"netherlands|madrid|barcelona|spain|belgrade|serbia|warsaw|poland|stockholm|sweden|lisbon|"
              r"portugal|zurich|switzerland",
    "canada": r"canada|toronto|vancouver|montreal|ottawa|waterloo",
    "bengaluru": r"bengaluru|bangalore",
    "bangalore": r"bengaluru|bangalore",
    "gurugram": r"gurugram|gurgaon",
}


def location_pattern(location: str) -> str:
    """Postgres regex (\\y = word boundary) for a region, city alias or literal location."""
    key = location.strip().lower()
    return rf"\y({LOCATION_ALIASES.get(key) or re.escape(key)})\y"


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


def _build_filter_sql(
    req: SearchRequest,
    excluded_companies: list[str],
    dismissed_ids: set[int],
    effective_remote_only: bool = False,
) -> tuple[str, list[Any]]:
    clauses = ["is_active = TRUE"]
    params: list[Any] = []

    if req.role_level and req.role_level != "all":
        clauses.append("role_level = %s")
        params.append(req.role_level)
    if effective_remote_only:
        clauses.append("is_remote = TRUE")
    if req.location:
        clauses.append(
            "(location ~* %s OR (is_remote = TRUE AND (location ILIKE '%%global%%' OR location ILIKE '%%anywhere%%' OR location ILIKE '%%worldwide%%')))"
        )
        params.append(location_pattern(req.location))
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
            "profile_skills": [],
            "excluded_companies": [],
            "saved_remote_only": False,
            "saved_embeddings": [],
            "dismissed_ids": set(),
            "dismissed_embeddings": [],
        }

    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT profile_embedding, profile_json, preferences_json FROM users WHERE user_id = %s",
                (user_id,),
            )
            urow = await cur.fetchone()
            profile_emb = _to_float_list(urow[0]) if urow and urow[0] is not None else None
            profile_json = (urow[1] or {}) if urow else {}
            prefs = (urow[2] or {}) if urow else {}
            excluded_companies = prefs.get("excluded_companies") or []
            saved_remote_only = bool(prefs.get("remote_only", False))
            profile_skills = profile_json.get("skills") or []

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
                    if emb_list is not None:
                        dismissed_embs.append(emb_list)

            # Every dismissal is a hard filter, so it is never limited to recent interactions
            await cur.execute(
                "SELECT job_id FROM user_interactions WHERE user_id = %s AND action = 'dismiss'",
                (user_id,),
            )
            dismissed_ids = {r[0] for r in await cur.fetchall()}

    return {
        "profile_embedding": profile_emb,
        "profile_skills": profile_skills,
        "excluded_companies": excluded_companies,
        "saved_remote_only": saved_remote_only,
        "saved_embeddings": saved_embs[:10],
        "dismissed_ids": dismissed_ids,
        "dismissed_embeddings": dismissed_embs[:10],
    }


def build_match_reasons(
    query: str,
    job_data: dict[str, Any],
    breakdown: dict[str, float],
    profile_skills: list[str],
    remote_requested: bool,
) -> list[str]:
    """
    Deterministic, zero-hallucination 'Why this match' reasons grounded strictly
    in observed skill overlap, title tokens, retrieval signals, and user actions.
    """
    reasons: list[str] = []

    # 1. Resume skill overlap (highest-signal personalization reason)
    if profile_skills and job_data["skills"]:
        cand_lower = {s.lower() for s in profile_skills}
        matched = [s for s in job_data["skills"] if s.lower() in cand_lower]
        if matched:
            shown = ", ".join(matched[:4])
            reasons.append(f"Matches {len(matched)} resume skill{'s' if len(matched) > 1 else ''}: {shown}")

    # 2. Exact word-boundary query tokens in job title
    q_tokens = [
        t for t in dict.fromkeys(re.findall(r"[a-zA-Z0-9]+", query.lower()))
        if len(t) >= 2 and t not in STOPWORDS
    ]
    title_l = job_data["title"].lower()
    title_hits = [t for t in q_tokens if re.search(rf"\b{re.escape(t)}\b", title_l)]
    if title_hits:
        reasons.append(f"Title matches: {', '.join(title_hits[:3])}")

    # 3. Retrieval & reranker signals
    bm25_r = breakdown.get("bm25_rank", 0)
    vec_r = breakdown.get("vec_rank", 0)
    if breakdown.get("rerank", 0) >= 0.55:
        reasons.append("High neural reranker relevance")
    elif bm25_r and bm25_r <= 15 and vec_r and vec_r <= 15:
        reasons.append("Strong keyword + semantic match")
    elif vec_r and vec_r <= 10:
        reasons.append("Strong semantic similarity")

    # 4. Behavioral affinity & remote filter
    if breakdown.get("save_affinity", 0) >= 0.65:
        reasons.append("Similar to roles you saved")
    if job_data["is_remote"] and (remote_requested or "remote" in query.lower()):
        reasons.append("Remote-friendly")

    return reasons[:3]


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
        logger.warning("Cohere rerank failed, falling back to weighted RRF: %s", exc)
        return None


async def search_jobs(req: SearchRequest) -> SearchResponse:
    """
    Two-stage retrieval & ranking pipeline:
      Stage 1: Concurrent OR-style Postgres FTS (ts_rank_cd) + pgvector HNSW cosine search -> Weighted RRF (0.35/0.65)
      Stage 2: Cross-encoder neural reranking (Cohere v3.5) + User Personalization (resume profile + saves/dismissals)
    Supports 'bm25', 'vector', 'hybrid', and 'hybrid_rerank' modes for apples-to-apples evaluation.
    """
    t0 = time.perf_counter()
    user_ctx = await _load_user_personalization(req.user_id)
    effective_remote_only = (
        req.remote_only if req.remote_only is not None else user_ctx["saved_remote_only"]
    )
    where_sql, filter_params = _build_filter_sql(
        req,
        excluded_companies=user_ctx["excluded_companies"],
        dismissed_ids=user_ctx["dismissed_ids"],
        effective_remote_only=effective_remote_only,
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
    or_tsq = build_or_tsquery(req.query)

    async def _run_bm25():
        if req.mode not in ("bm25", "hybrid", "hybrid_rerank") or not or_tsq:
            return []
        async with get_conn() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"""
                    SELECT id, source, company, title, location, is_remote, role_level, url,
                           structured_reqs, first_seen_at, last_seen_at, LEFT(description_text, 1200), {emb_col},
                           ts_rank_cd(search_vector, to_tsquery('english', %s), 32) AS bm25_score
                    FROM jobs
                    WHERE {where_sql}
                      AND search_vector @@ to_tsquery('english', %s)
                    ORDER BY bm25_score DESC
                    LIMIT %s
                    """,
                    [or_tsq, *filter_params, or_tsq, candidate_pool],
                )
                return await cur.fetchall()

    degraded: list[bool] = []

    async def _run_vector():
        if req.mode not in ("vector", "hybrid", "hybrid_rerank"):
            return []
        try:
            query_vec = await embed_query(req.query)
        except Exception as exc:
            if req.mode == "vector":
                raise
            logger.warning("Query embedding failed, using keyword search only: %s", exc)
            degraded.append(True)
            return []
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

    # Run Stage 1A (OR-BM25) and Stage 1B (Vector HNSW) concurrently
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
            breakdown = {"cosine_sim": round(base, 4), "vec_rank": float(vec_ranks.get(jid, 0)), "base": round(base, 4)}
        else:
            rrf = 0.0
            if jid in bm25_ranks:
                rrf += BM25_RRF_WEIGHT / (RRF_K + bm25_ranks[jid])
            if jid in vec_ranks:
                rrf += VECTOR_RRF_WEIGHT / (RRF_K + vec_ranks[jid])
            base = rrf
            breakdown = {
                "bm25_rank": float(bm25_ranks.get(jid, 0)),
                "vec_rank": float(vec_ranks.get(jid, 0)),
                "weighted_rrf": round(rrf, 5),
            }
        scored.append((jid, base, breakdown))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_candidates = scored[:25]

    reranked = False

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
            reranked = True

    # Stage 2B: Personalization (Resume profile similarity + Save/Dismiss feedback)
    final_ranked: list[tuple[int, float, dict[str, float]]] = []
    max_base = max((s for _, s, _ in top_candidates), default=1.0) or 1.0

    for jid, base, breakdown in top_candidates:
        # RRF/BM25 scores are tiny, so normalize them (including when rerank was unavailable)
        needs_norm = req.mode in ("bm25", "hybrid") or (req.mode == "hybrid_rerank" and not reranked)
        norm_base = base / max_base if needs_norm else base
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
            match_reasons=build_match_reasons(
                query=req.query,
                job_data=row_map[jid],
                breakdown=breakdown,
                profile_skills=user_ctx["profile_skills"],
                remote_requested=effective_remote_only,
            ),
            score=round(score, 4),
            score_breakdown=breakdown,
            first_seen_at=row_map[jid]["first_seen_at"],
            last_seen_at=row_map[jid]["last_seen_at"],
        )
        for jid, score, breakdown in top_final
    ]

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return SearchResponse(
        degraded=bool(degraded),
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
