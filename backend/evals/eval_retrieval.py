"""
Offline Retrieval Evaluation Harness
Compares 4 search strategies on the live PostgreSQL + pgvector index:
  1. bm25           (Postgres full-text search only)
  2. vector         (pgvector HNSW cosine similarity only)
  3. hybrid         (BM25 + Vector combined via Reciprocal Rank Fusion)
  4. hybrid_rerank  (Hybrid RRF + Neural Cross-Encoder Reranking via Cohere v3.5)

Computes:
  - Hit@10   (fraction of queries with at least one relevant result in top 10)
  - MRR@10   (Mean Reciprocal Rank of first relevant result)
  - NDCG@10  (Normalized Discounted Cumulative Gain against pooled ideal ranking across all 4 modes; strictly in [0, 1])
  - Mean & P95 Latency (ms)
"""

import asyncio
import json
import math
from dataclasses import dataclass
from pathlib import Path

from app.db import close_db_pool, init_db_pool
from app.models import JobCard, SearchRequest
from app.search.engine import search_jobs


@dataclass
class EvalQuery:
    query: str
    title_keywords: list[str]         # Strong title relevance signal
    domain_keywords: list[str]        # Core technical/domain relevance signal
    role_level: str | None = None
    remote_only: bool = False
    location: str | None = None


EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery("python backend software engineer internship", ["intern", "backend", "software"], ["python", "api", "fastapi", "backend"], role_level="internship"),
    EvalQuery("machine learning ai engineer llm agents", ["ml", "ai", "machine learning", "applied"], ["llm", "agent", "model", "pytorch", "inference"]),
    EvalQuery("frontend react typescript engineer", ["frontend", "front-end", "ui", "web", "react"], ["react", "typescript", "javascript", "css"]),
    EvalQuery("full stack engineer startup", ["full stack", "fullstack", "product engineer"], ["react", "typescript", "python", "node", "sql"]),
    EvalQuery("data engineer sql pipeline spark", ["data engineer", "analytics engineer", "data"], ["sql", "spark", "airflow", "pipeline", "warehouse"]),
    EvalQuery("distributed systems infrastructure golang rust", ["infrastructure", "systems", "distributed", "platform"], ["go", "golang", "rust", "kubernetes", "distributed"]),
    EvalQuery("applied ai research scientist", ["research", "scientist", "applied ai"], ["research", "model", "training", "llm", "deep learning"]),
    EvalQuery("mobile engineer android ios", ["mobile", "android", "ios"], ["kotlin", "swift", "android", "ios", "mobile"]),
    EvalQuery("security engineer application cloud", ["security", "appsec", "infosec", "trust"], ["security", "vulnerability", "cloud", "auth"]),
    EvalQuery("devops site reliability kubernetes aws", ["sre", "reliability", "devops", "cloud", "infrastructure"], ["kubernetes", "aws", "terraform", "docker"]),
    EvalQuery("software engineer remote python", ["software", "backend", "engineer"], ["python", "api", "sql"], remote_only=True),
    EvalQuery("software engineering intern summer", ["intern", "internship"], ["software", "engineer", "code", "system"], role_level="internship"),
    EvalQuery("data science analytics intern", ["data", "analytics", "science"], ["sql", "python", "metrics", "experiment"]),
    EvalQuery("developer relations solutions engineer api", ["solutions", "developer", "forward deployed", "customer"], ["api", "sdk", "integration", "technical"]),
    EvalQuery("database storage engine postgres internals", ["database", "storage", "query", "postgres"], ["postgres", "sql", "storage", "index", "distributed"]),
    EvalQuery("search ranking recommendation systems ml", ["search", "ranking", "recommendation", "retrieval", "ml"], ["search", "ranking", "embeddings", "retrieval"]),
    EvalQuery("payments fintech backend java go", ["payments", "fintech", "billing", "backend"], ["payments", "java", "go", "api", "transaction"]),
    EvalQuery("platform engineering developer productivity", ["platform", "productivity", "tooling", "developer"], ["ci/cd", "build", "developer", "infrastructure"]),
    EvalQuery("new grad software engineer", ["new grad", "grad", "university", "early career", "software"], ["software", "engineer", "computer science"], role_level="new_grad"),
    EvalQuery("india bengaluru software engineer", ["software", "engineer", "sde", "developer"], ["bengaluru", "bangalore", "india"], location="India"),
]


def grade_result(job: JobCard, eq: EvalQuery) -> int:
    """
    Deterministic graded relevance rubric (0..3):
      3 = Strong title match + strong domain/skill match
      2 = Title match OR 2+ domain keyword matches
      1 = 1 domain keyword match
      0 = Not relevant (or fails hard remote filter)
    """
    if eq.remote_only and not job.is_remote:
        return 0
    title_l = job.title.lower()
    body_l = f"{job.title} {job.company} {job.location} {' '.join(job.skills)} {job.summary}".lower()

    title_hit = any(k in title_l for k in eq.title_keywords)
    domain_hits = sum(1 for k in eq.domain_keywords if k in body_l)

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


async def run_retrieval_eval() -> dict:
    await init_db_pool()
    modes = ["bm25", "vector", "hybrid", "hybrid_rerank"]
    # Store raw results per (mode, query_idx) so we can compute pooled ideal IDCG across all modes
    all_runs: dict[str, list[tuple[list[JobCard], float]]] = {m: [] for m in modes}

    try:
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
                all_runs[mode].append((res.results, res.latency_ms))

        # Compute pooled ideal DCG@10 per query from the union of all retrieved unique jobs across all 4 modes
        ideal_dcgs: list[float] = []
        for q_idx, eq in enumerate(EVAL_QUERIES):
            pooled_grades: dict[int, int] = {}
            for mode in modes:
                jobs_list, _ = all_runs[mode][q_idx]
                for job in jobs_list:
                    pooled_grades[job.id] = grade_result(job, eq)
            best_possible = sorted(pooled_grades.values(), reverse=True)[:10]
            ideal_dcgs.append(dcg_at_k(best_possible, 10))

        report: dict[str, dict] = {}
        n = len(EVAL_QUERIES)
        for mode in modes:
            hits_at_10 = 0
            strong_hits_at_3 = 0
            mrrs: list[float] = []
            ndcgs: list[float] = []
            latencies: list[float] = []

            for q_idx, eq in enumerate(EVAL_QUERIES):
                jobs_list, lat = all_runs[mode][q_idx]
                latencies.append(lat)
                grades = [grade_result(j, eq) for j in jobs_list]

                if any(g >= 2 for g in grades):
                    hits_at_10 += 1
                if any(g == 3 for g in grades[:3]):
                    strong_hits_at_3 += 1

                rr = 0.0
                for rank_i, g in enumerate(grades, start=1):
                    if g >= 2:
                        rr = 1.0 / rank_i
                        break
                mrrs.append(rr)

                idcg = ideal_dcgs[q_idx]
                ndcgs.append(dcg_at_k(grades, 10) / idcg if idcg > 0 else 0.0)

            report[mode] = {
                "queries": n,
                "hit_rate_at_10": round(hits_at_10 / n, 4),
                "strong_hit_at_3": round(strong_hits_at_3 / n, 4),
                "mrr_at_10": round(sum(mrrs) / n, 4),
                "ndcg_at_10": round(sum(ndcgs) / n, 4),
                "mean_latency_ms": round(sum(latencies) / n, 1),
                "p95_latency_ms": round(percentile(latencies, 95), 1),
            }
            print(
                f"[{mode:14s}] Hit@10={report[mode]['hit_rate_at_10']:.3f} | "
                f"Top3Strong={report[mode]['strong_hit_at_3']:.3f} | "
                f"MRR@10={report[mode]['mrr_at_10']:.3f} | "
                f"NDCG@10={report[mode]['ndcg_at_10']:.3f} | "
                f"mean={report[mode]['mean_latency_ms']}ms | p95={report[mode]['p95_latency_ms']}ms"
            )

        out_path = Path(__file__).parent / "retrieval_results.json"
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved retrieval eval report to {out_path}")
        return report
    finally:
        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(run_retrieval_eval())
