"""
Offline Retrieval Evaluation Harness (Whole-Corpus Heuristic Relevance Labels)

Compares 4 search strategies on the live PostgreSQL + pgvector index:
  1. bm25           (Fair OR-style Postgres full-text search ranked by ts_rank_cd)
  2. vector         (pgvector HNSW cosine similarity only)
  3. hybrid         (OR-BM25 + Vector combined via Weighted RRF: 0.35 / 0.65)
  4. hybrid_rerank  (Weighted Hybrid RRF + Neural Cross-Encoder Reranking via Cohere v3.5)

Rigor guarantees:
  - Uses regex word-boundary matching (\\b...\\b) so short tokens like 'ai', 'go', 'ui', 'ios'
    never false-match substrings ('email', 'google', 'build', 'scenarios').
  - Evaluates EVERY eligible job in the full active corpus (not just the pooled top-10 of the 4 systems)
    to compute a true whole-corpus Ideal DCG@10 and real Recall@10.
  - Reports non-saturated StrongHit@10 and MRR@10 at grade == 3 so systems can be cleanly differentiated.
  - Captures worst-performing queries and their actual wrong top-3 results for error/failure analysis.
"""

import asyncio
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from app.db import close_db_pool, get_conn, init_db_pool
from app.models import JobCard, SearchRequest
from app.search.engine import search_jobs


@dataclass
class EvalQuery:
    query: str
    title_keywords: list[str]         # Word-boundary title relevance signals
    domain_keywords: list[str]        # Word-boundary core technical/domain signals
    role_level: str | None = None
    remote_only: bool = False
    location: str | None = None


EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery("python backend software engineer internship", ["intern", "internship", "backend", "software"], ["python", "api", "fastapi", "backend", "sql"], role_level="internship"),
    EvalQuery("machine learning ai engineer llm agents", ["ml", "ai", "machine learning", "applied ai"], ["llm", "agent", "agents", "model", "pytorch", "inference"]),
    EvalQuery("frontend react typescript engineer", ["frontend", "front-end", "ui", "web", "react"], ["react", "typescript", "javascript", "css", "frontend"]),
    EvalQuery("full stack engineer startup", ["full stack", "fullstack", "full-stack", "product engineer"], ["react", "typescript", "python", "node", "sql"]),
    EvalQuery("data engineer sql pipeline spark", ["data engineer", "analytics engineer", "data"], ["sql", "spark", "airflow", "pipeline", "warehouse", "etl"]),
    EvalQuery("distributed systems infrastructure golang rust", ["infrastructure", "systems", "distributed", "platform"], ["go", "golang", "rust", "kubernetes", "distributed"]),
    EvalQuery("applied ai research scientist", ["research", "scientist", "applied ai"], ["research", "model", "training", "llm", "deep learning"]),
    EvalQuery("mobile engineer android ios", ["mobile", "android", "ios"], ["kotlin", "swift", "android", "ios", "mobile"]),
    EvalQuery("security engineer application cloud", ["security", "appsec", "infosec", "trust"], ["security", "vulnerability", "cloud", "auth", "cryptography"]),
    EvalQuery("devops site reliability kubernetes aws", ["sre", "reliability", "devops", "cloud", "infrastructure"], ["kubernetes", "aws", "terraform", "docker", "linux"]),
    EvalQuery("software engineer remote python", ["software", "backend", "engineer"], ["python", "api", "sql", "backend"], remote_only=True),
    EvalQuery("software engineering intern summer", ["intern", "internship"], ["software", "engineer", "systems", "python", "java"], role_level="internship"),
    EvalQuery("data science analytics intern", ["data", "analytics", "science", "scientist"], ["sql", "python", "metrics", "experiment", "statistics"]),
    EvalQuery("developer relations solutions engineer api", ["solutions", "developer", "forward deployed", "customer"], ["api", "sdk", "integration", "technical", "enterprise"]),
    EvalQuery("database storage engine postgres internals", ["database", "storage", "query", "postgres"], ["postgres", "postgresql", "sql", "storage", "index", "distributed"]),
    EvalQuery("search ranking recommendation systems ml", ["search", "ranking", "recommendation", "retrieval", "ml"], ["search", "ranking", "embeddings", "retrieval", "personalization"]),
    EvalQuery("payments fintech backend java go", ["payments", "fintech", "billing", "backend"], ["payments", "java", "go", "api", "transaction", "ledger"]),
    EvalQuery("platform engineering developer productivity", ["platform", "productivity", "tooling", "developer"], ["ci/cd", "build", "developer", "infrastructure", "platform"]),
    EvalQuery("new grad software engineer", ["new grad", "grad", "university", "early career", "software"], ["software", "engineer", "computer science", "degree"], role_level="new_grad"),
    EvalQuery("india bengaluru software engineer", ["software", "engineer", "sde", "developer", "backend"], ["bengaluru", "bangalore", "india", "python", "java"], location="India"),
]


def has_kw(text: str, kws: list[str]) -> bool:
    """Strict word-boundary keyword check (prevents 'ai' matching 'email' or 'go' matching 'google')."""
    return any(re.search(rf"\b{re.escape(k)}\b", text, re.IGNORECASE) is not None for k in kws)


def count_kws(text: str, kws: list[str]) -> int:
    return sum(1 for k in kws if re.search(rf"\b{re.escape(k)}\b", text, re.IGNORECASE) is not None)


def grade_result(job: JobCard, eq: EvalQuery) -> int:
    """
    Deterministic word-boundary heuristic relevance rubric (0..3):
      3 = Title matches role signal AND >= 2 domain/skill signals match
      2 = Title matches OR >= 2 domain/skill signals match
      1 = Exactly 1 domain/skill signal matches
      0 = Not relevant (or fails hard constraints)
    """
    if eq.remote_only and not job.is_remote:
        return 0
    if eq.role_level and job.role_level != eq.role_level:
        return 0
    if eq.location:
        loc_l = job.location.lower()
        target_l = eq.location.lower()
        is_global_remote = job.is_remote and any(w in loc_l for w in ("global", "anywhere", "worldwide"))
        if target_l not in loc_l and not is_global_remote:
            return 0

    body = f"{job.title} {job.company} {job.location} {' '.join(job.skills)} {job.summary}"
    title_hit = has_kw(job.title, eq.title_keywords)
    domain_hits = count_kws(body, eq.domain_keywords)

    if title_hit and domain_hits >= 2:
        return 3
    if title_hit or domain_hits >= 2:
        return 2
    if domain_hits == 1:
        return 1
    return 0


def dcg_at_k(grades: list[int], k: int = 10) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(math.ceil((p / 100.0) * len(s))) - 1)
    return s[max(0, idx)]


async def load_full_active_corpus() -> list[JobCard]:
    """Load all active jobs so ideal DCG@10 and Recall@10 are computed against the true full corpus."""
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, source, company, title, location, is_remote, role_level, url,
                       structured_reqs, LEFT(description_text, 1200)
                FROM jobs
                WHERE is_active = TRUE
                """
            )
            rows = await cur.fetchall()
    corpus: list[JobCard] = []
    for r in rows:
        reqs = r[8] or {}
        corpus.append(
            JobCard(
                id=r[0],
                source=r[1],
                company=r[2],
                title=r[3],
                location=r[4],
                is_remote=r[5],
                role_level=r[6],
                url=r[7],
                summary=reqs.get("summary") or (r[9][:240].replace("\n", " ").strip()),
                skills=reqs.get("skills") or [],
            )
        )
    return corpus


async def run_retrieval_eval() -> dict:
    await init_db_pool()
    modes = ["bm25", "vector", "hybrid", "hybrid_rerank"]
    all_runs: dict[str, list[tuple[list[JobCard], float]]] = {m: [] for m in modes}

    try:
        corpus = await load_full_active_corpus()
        print(f"Loaded full active corpus: {len(corpus)} jobs")

        # True whole-corpus ground-truth grades per query
        corpus_ideal_dcg: list[float] = []
        corpus_grade3_ids: list[set[int]] = []
        corpus_top3_ideal: list[list[dict]] = []

        for eq in EVAL_QUERIES:
            graded = [(job, grade_result(job, eq)) for job in corpus]
            graded.sort(key=lambda x: x[1], reverse=True)
            corpus_ideal_dcg.append(dcg_at_k([g for _, g in graded[:10]], 10))
            corpus_grade3_ids.append({job.id for job, g in graded if g == 3})
            corpus_top3_ideal.append(
                [{"id": j.id, "company": j.company, "title": j.title, "grade": g} for j, g in graded[:3]]
            )

        for mode in modes:
            for idx_q, eq in enumerate(EVAL_QUERIES):
                if mode == "hybrid_rerank" and idx_q > 0:
                    # Respect Cohere free trial 10 RPM limit (latency is measured inside search_jobs)
                    await asyncio.sleep(6.2)
                req = SearchRequest(
                    query=eq.query,
                    role_level=eq.role_level,
                    location=eq.location,
                    remote_only=eq.remote_only,
                    limit=10,
                    mode=mode,  # type: ignore[arg-type]
                )
                res = await search_jobs(req)
                for _ in range(3):
                    if not res.degraded:
                        break
                    await asyncio.sleep(30)  # embedding rate limit
                    res = await search_jobs(req)
                if res.degraded:
                    raise RuntimeError(f"Embedding unavailable; refusing to score keyword fallback as {mode}")
                all_runs[mode].append((res.results, res.latency_ms))

        report: dict[str, dict] = {}
        failure_analysis: list[dict] = []

        for mode in modes:
            strong_hits_10 = 0
            eligible_grade3_queries = 0
            recalls_10: list[float] = []
            mrrs_grade3: list[float] = []
            ndcgs_10: list[float] = []
            latencies: list[float] = []
            per_query_ndcg: list[tuple[float, int]] = []

            for q_idx, eq in enumerate(EVAL_QUERIES):
                jobs_list, lat = all_runs[mode][q_idx]
                latencies.append(lat)
                grades = [grade_result(j, eq) for j in jobs_list]
                idcg = corpus_ideal_dcg[q_idx]
                q_ndcg = dcg_at_k(grades, 10) / idcg if idcg > 0 else 0.0
                ndcgs_10.append(q_ndcg)
                per_query_ndcg.append((q_ndcg, q_idx))

                g3_set = corpus_grade3_ids[q_idx]
                if g3_set:
                    eligible_grade3_queries += 1
                    retrieved_g3 = sum(1 for j in jobs_list[:10] if j.id in g3_set)
                    denom = min(10, len(g3_set))
                    recalls_10.append(retrieved_g3 / denom)
                    if retrieved_g3 > 0:
                        strong_hits_10 += 1

                    rr = 0.0
                    for rank_i, g in enumerate(grades, start=1):
                        if g == 3:
                            rr = 1.0 / rank_i
                            break
                    mrrs_grade3.append(rr)

            n = len(EVAL_QUERIES)
            g3_n = max(eligible_grade3_queries, 1)
            report[mode] = {
                "queries": n,
                "queries_with_grade3_in_corpus": eligible_grade3_queries,
                "strong_hit_at_10": round(strong_hits_10 / g3_n, 4),
                "recall_at_10_grade3": round(sum(recalls_10) / g3_n, 4),
                "mrr_at_10_grade3": round(sum(mrrs_grade3) / g3_n, 4),
                "ndcg_at_10_whole_corpus": round(sum(ndcgs_10) / n, 4),
                "mean_latency_ms": round(sum(latencies) / n, 1),
                "p95_latency_ms": round(percentile(latencies, 95), 1),
            }
            print(
                f"[{mode:14s}] StrongHit@10={report[mode]['strong_hit_at_10']:.3f} | "
                f"Recall@10(g3)={report[mode]['recall_at_10_grade3']:.3f} | "
                f"MRR@10(g3)={report[mode]['mrr_at_10_grade3']:.3f} | "
                f"NDCG@10={report[mode]['ndcg_at_10_whole_corpus']:.3f} | "
                f"mean={report[mode]['mean_latency_ms']}ms"
            )

            if mode == "hybrid_rerank":
                per_query_ndcg.sort(key=lambda x: x[0])
                for q_ndcg, q_idx in per_query_ndcg[:3]:
                    eq = EVAL_QUERIES[q_idx]
                    jobs_list, _ = all_runs[mode][q_idx]
                    failure_analysis.append(
                        {
                            "query": eq.query,
                            "hybrid_rerank_ndcg": round(q_ndcg, 4),
                            "bm25_top3": [
                                {"id": j.id, "company": j.company, "title": j.title, "grade": grade_result(j, eq)}
                                for j in all_runs["bm25"][q_idx][0][:3]
                            ],
                            "hybrid_rerank_top3": [
                                {"id": j.id, "company": j.company, "title": j.title, "grade": grade_result(j, eq)}
                                for j in jobs_list[:3]
                            ],
                            "whole_corpus_ideal_top3": corpus_top3_ideal[q_idx],
                        }
                    )

        output = {
            "corpus_size": len(corpus),
            "label_methodology": "Deterministic word-boundary heuristic relevance labels (0..3) graded across the full active corpus",
            "metrics": report,
            "worst_3_queries_failure_analysis": failure_analysis,
        }
        out_path = Path(__file__).parent / "retrieval_results.json"
        out_path.write_text(json.dumps(output, indent=2))
        print(f"\nSaved whole-corpus retrieval eval report + failure analysis to {out_path}")
        return output
    finally:
        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(run_retrieval_eval())
