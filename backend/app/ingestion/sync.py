import argparse
import asyncio
import json
import logging
import re
from collections import defaultdict

import httpx

from app.db import close_db_pool, get_conn, init_db_pool, init_schema
from app.ingestion.sources import (
    ASHBY_BOARDS,
    GREENHOUSE_BOARDS,
    LEVER_BOARDS,
    RawJob,
    fetch_ashby_board,
    fetch_greenhouse_board,
    fetch_lever_board,
)
from app.llm import embed_texts, extract_structured
from app.models import StructuredJobRequirements

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Fast regex skill extractor for baseline metadata (augmented by LLM structured extraction on early-career roles)
COMMON_SKILLS = [
    "Python", "FastAPI", "Django", "Flask", "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis",
    "TypeScript", "JavaScript", "React", "Next.js", "Node.js", "Go", "Golang", "Rust", "Java",
    "Spring Boot", "C++", "Kotlin", "Swift", "Docker", "Kubernetes", "AWS", "GCP", "Azure",
    "PyTorch", "TensorFlow", "LLM", "RAG", "LangChain", "Embeddings", "pgvector", "Kafka",
    "Spark", "Airflow", "GraphQL", "REST", "gRPC", "Git", "Linux", "Terraform", "CI/CD",
]


def extract_fast_skills(text: str) -> list[str]:
    found: list[str] = []
    for skill in COMMON_SKILLS:
        pattern = r"(?i)(?<![a-zA-Z0-9])" + re.escape(skill) + r"(?![a-zA-Z0-9])"
        if re.search(pattern, text):
            found.append(skill)
    return found[:12]


def build_embedding_text(job: RawJob) -> str:
    """High-signal semantic document (~850 chars) fed into the embedding model."""
    skills = ", ".join(extract_fast_skills(f"{job.title}\n{job.description_text}"))
    return (
        f"Title: {job.title}\n"
        f"Company: {job.company}\n"
        f"Level: {job.role_level} | Location: {job.location} ({'Remote' if job.is_remote else 'On-site/Hybrid'})\n"
        f"Skills: {skills}\n"
        f"{job.description_text[:600]}"
    )


async def fetch_all_boards(
    max_jobs_per_board: int | None = None,
) -> tuple[list[RawJob], dict[str, set[str]], set[tuple[str, str]]]:
    """
    Fetch all configured Greenhouse, Lever, and Ashby boards concurrently.
    Returns (capped_jobs, succeeded_boards_by_source, all_open_keys). Tombstoning uses
    all_open_keys (before the per-board cap) and only boards that actually succeeded.
    """
    sem = asyncio.Semaphore(10)
    all_jobs: list[RawJob] = []
    open_keys: set[tuple[str, str]] = set()
    succeeded_boards: dict[str, set[str]] = defaultdict(set)

    async with httpx.AsyncClient(
        headers={"User-Agent": "InternPulseBot/1.0 (student career discovery)"},
        follow_redirects=True,
    ) as client:

        async def _run(source: str, slug: str, company: str, fn):
            async with sem:
                jobs, ok = await fn(client, slug, company)
                if ok:
                    succeeded_boards[source].add(slug)
                    open_keys.update((j.source, j.source_job_id) for j in jobs)
                    if max_jobs_per_board is not None:
                        # Prioritize internships / new_grad / junior roles when capping per board
                        priority = {"internship": 0, "new_grad": 1, "junior": 2, "unknown": 3, "mid_senior": 4}
                        jobs.sort(key=lambda j: priority.get(j.role_level, 9))
                        jobs = jobs[:max_jobs_per_board]
                    all_jobs.extend(jobs)
                    logger.info("[%s] %s (%s): fetched %d tech roles", source, company, slug, len(jobs))

        tasks = []
        for slug, company in GREENHOUSE_BOARDS:
            tasks.append(_run("greenhouse", slug, company, fetch_greenhouse_board))
        for slug, company in LEVER_BOARDS:
            tasks.append(_run("lever", slug, company, fetch_lever_board))
        for slug, company in ASHBY_BOARDS:
            tasks.append(_run("ashby", slug, company, fetch_ashby_board))

        await asyncio.gather(*tasks)

    return all_jobs, succeeded_boards, open_keys


async def run_incremental_sync(
    max_jobs_per_board: int | None = 35,
    llm_enrich_limit: int = 30,
) -> dict:
    """
    Incremental ingestion pipeline:
    1. Fetches live postings across Greenhouse, Lever, and Ashby.
    2. Diffs against existing DB rows via SHA-256 content_hash:
       - Unchanged active jobs -> bump last_seen_at only (0 embedding calls).
       - New or modified jobs -> batch-embed + optional Pydantic LLM enrichment + upsert.
       - Jobs missing from succeeded boards -> soft-delete (is_active = FALSE).
    3. Logs full audit metrics to sync_runs.
    """
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO sync_runs (status) VALUES ('running') RETURNING id"
            )
            sync_run_id = (await cur.fetchone())[0]
        await conn.commit()

    try:
        fetched_jobs, succeeded_boards, open_keys = await fetch_all_boards(max_jobs_per_board=max_jobs_per_board)
        logger.info("Total fetched jobs: %d from %d boards", len(fetched_jobs), sum(len(v) for v in succeeded_boards.values()))

        # Load existing index state
        existing: dict[tuple[str, str], tuple[int, str, bool]] = {}
        async with get_conn() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT id, source, source_job_id, content_hash, is_active FROM jobs")
                for row in await cur.fetchall():
                    existing[(row[1], row[2])] = (row[0], row[3], row[4])

        to_upsert: list[tuple[RawJob, bool]] = []  # (job, is_new)
        unchanged_ids: list[int] = []
        reclassified: list[tuple[bool, str, str, int]] = []

        for job in fetched_jobs:
            key = (job.source, job.source_job_id)
            if key in existing:
                job_id, old_hash, was_active = existing[key]
                if old_hash == job.content_hash and was_active:
                    unchanged_ids.append(job_id)
                    reclassified.append((job.is_remote, job.role_level, job.role_level, job.role_level, job_id))
                else:
                    to_upsert.append((job, False))
            else:
                to_upsert.append((job, True))

        # 1. Touch unchanged jobs in one query (0 API cost)
        if unchanged_ids:
            async with get_conn() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "UPDATE jobs SET last_seen_at = NOW() WHERE id = ANY(%s)",
                        (unchanged_ids,),
                    )
                    # Apply classifier fixes to unchanged rows without discarding LLM-enriched levels:
                    # explicit seniority always wins, other levels only fill 'unknown', and rows once
                    # tagged internship because of 'Internal'/'International' are reset.
                    await cur.executemany(
                        "UPDATE jobs SET is_remote = %s, "
                        "role_level = CASE "
                        "WHEN %s = 'mid_senior' THEN 'mid_senior' "
                        "WHEN role_level = 'unknown' THEN %s "
                        "WHEN role_level = 'internship' AND title ~* '\\y(internal|international)' THEN %s "
                        "ELSE role_level END WHERE id = %s",
                        reclassified,
                    )
                await conn.commit()

        # 2. Stream-embed and commit new & changed jobs in chunks of 25 (resilient & resumable)
        inserted = 0
        updated = 0
        enriched_count = 0
        chunk_size = 25
        if to_upsert:
            logger.info("Embedding & upserting %d new/changed jobs in chunks of %d (skipping %d unchanged)...", len(to_upsert), chunk_size, len(unchanged_ids))
            for start in range(0, len(to_upsert), chunk_size):
                chunk = to_upsert[start : start + chunk_size]
                embed_inputs = [build_embedding_text(job) for job, _ in chunk]
                vectors = await embed_texts(embed_inputs, task_type="RETRIEVAL_DOCUMENT", batch_size=chunk_size)

                # Prepare structured metadata BEFORE opening Postgres transaction (never hold DB locks across LLM calls)
                prepared_rows = []
                for (job, is_new), vec in zip(chunk, vectors):
                    fast_skills = extract_fast_skills(f"{job.title}\n{job.description_text}")
                    structured = {
                        "role_level": job.role_level,
                        "skills": fast_skills,
                        "nice_to_have": [],
                        "locations": [job.location],
                        "is_remote_friendly": job.is_remote,
                        "stipend_or_salary": None,
                        "summary": job.description_text[:280].replace("\n", " ").strip(),
                    }

                    if enriched_count < llm_enrich_limit and job.role_level in ("internship", "new_grad", "junior"):
                        try:
                            reqs, _ = await extract_structured(
                                prompt=(
                                    f"Extract structured job requirements from this posting.\n\n"
                                    f"Company: {job.company}\nTitle: {job.title}\nLocation: {job.location}\n\n"
                                    f"Description:\n{job.description_text[:2500]}"
                                ),
                                schema=StructuredJobRequirements,
                                system_instruction="Be accurate and concise. Never invent compensation or skills not in the text.",
                                max_retries=1,
                            )
                            structured = reqs.model_dump()
                            if reqs.role_level != "unknown":
                                job.role_level = reqs.role_level
                            enriched_count += 1
                        except Exception as exc:
                            logger.warning("LLM enrichment skipped for %s: %s", job.title, exc)

                    prepared_rows.append((job, is_new, structured, vec))

                async with get_conn() as conn:
                    async with conn.cursor() as cur:
                        for job, is_new, structured, vec in prepared_rows:
                            await cur.execute(
                                """
                                INSERT INTO jobs (
                                    source, source_job_id, company, title, location, is_remote,
                                    role_level, url, description_text, content_hash, structured_reqs,
                                    embedding, is_active, first_seen_at, last_seen_at, updated_at
                                ) VALUES (
                                    %s, %s, %s, %s, %s, %s,
                                    %s, %s, %s, %s, %s::jsonb,
                                    %s, TRUE, NOW(), NOW(), NOW()
                                )
                                ON CONFLICT (source, source_job_id) DO UPDATE SET
                                    company = EXCLUDED.company,
                                    title = EXCLUDED.title,
                                    location = EXCLUDED.location,
                                    is_remote = EXCLUDED.is_remote,
                                    role_level = EXCLUDED.role_level,
                                    url = EXCLUDED.url,
                                    description_text = EXCLUDED.description_text,
                                    content_hash = EXCLUDED.content_hash,
                                    structured_reqs = EXCLUDED.structured_reqs,
                                    embedding = EXCLUDED.embedding,
                                    is_active = TRUE,
                                    last_seen_at = NOW(),
                                    updated_at = NOW()
                                """,
                                (
                                    job.source,
                                    job.source_job_id,
                                    job.company,
                                    job.title,
                                    job.location,
                                    job.is_remote,
                                    job.role_level,
                                    job.url,
                                    job.description_text,
                                    job.content_hash,
                                    json.dumps(structured),
                                    vec,
                                ),
                            )
                            if is_new:
                                inserted += 1
                            else:
                                updated += 1
                    await conn.commit()
                logger.info("Committed chunk %d/%d (%d inserted, %d updated)", min(start + chunk_size, len(to_upsert)), len(to_upsert), inserted, updated)

        # 3. Tombstone closed/removed jobs ONLY for boards that succeeded in this run
        to_deactivate_ids: list[int] = []
        for (source, source_job_id), (job_id, _, was_active) in existing.items():
            if not was_active:
                continue
            board_slug = source_job_id.split(":", 1)[0]
            if board_slug in succeeded_boards.get(source, set()) and (source, source_job_id) not in open_keys:
                to_deactivate_ids.append(job_id)

        # Re-open rows that are still listed but were wrongly closed by the old per-board cap
        fetched_keys = {(j.source, j.source_job_id) for j in fetched_jobs}
        to_reopen_ids = [
            job_id for key, (job_id, _, was_active) in existing.items()
            if not was_active and key in open_keys and key not in fetched_keys
        ]
        if to_reopen_ids:
            async with get_conn() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "UPDATE jobs SET is_active = TRUE, updated_at = NOW() WHERE id = ANY(%s)",
                        (to_reopen_ids,),
                    )
                await conn.commit()

        deactivated = 0
        if to_deactivate_ids:
            async with get_conn() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "UPDATE jobs SET is_active = FALSE, updated_at = NOW() WHERE id = ANY(%s)",
                        (to_deactivate_ids,),
                    )
                    deactivated = len(to_deactivate_ids)
                await conn.commit()

        summary = {
            "sync_run_id": sync_run_id,
            "total_fetched": len(fetched_jobs),
            "unchanged_skipped": len(unchanged_ids),
            "inserted": inserted,
            "updated": updated,
            "deactivated": deactivated,
            "status": "completed",
        }
        async with get_conn() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE sync_runs
                    SET finished_at = NOW(), total_fetched = %s, inserted = %s,
                        updated = %s, deactivated = %s, status = 'completed'
                    WHERE id = %s
                    """,
                    (len(fetched_jobs), inserted, updated, deactivated, sync_run_id),
                )
            await conn.commit()

        logger.info("Sync complete: %s", summary)
        return summary

    except Exception as exc:
        logger.exception("Sync failed: %s", exc)
        async with get_conn() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE sync_runs SET finished_at = NOW(), status = 'failed', error_message = %s WHERE id = %s",
                    (str(exc)[:1000], sync_run_id),
                )
            await conn.commit()
        raise


async def _main():
    parser = argparse.ArgumentParser(description="Run InternPulse incremental job sync")
    parser.add_argument("--max-per-board", type=int, default=35)
    parser.add_argument("--llm-enrich-limit", type=int, default=25)
    args = parser.parse_args()

    await init_db_pool()
    await init_schema()
    try:
        await run_incremental_sync(
            max_jobs_per_board=args.max_per_board,
            llm_enrich_limit=args.llm_enrich_limit,
        )
    finally:
        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(_main())
