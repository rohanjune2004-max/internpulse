"""
Retrieval comparison through the deployed API (no database or API keys needed).

Uses the same 20 queries and grading rule as eval_retrieval.py, but ideal DCG@10 and
Recall@10 are POOLED over the results returned by the four modes, because the API does
not list the whole corpus. Do not compare those two columns with whole-corpus figures.

    uv run python -m evals.eval_retrieval_api
"""

import json
import time
from pathlib import Path

import httpx

from app.models import JobCard
from evals.eval_retrieval import EVAL_QUERIES, dcg_at_k, grade_result

API = "https://internpulse-tdqw.onrender.com/api/search"
MODES = ["bm25", "vector", "hybrid", "hybrid_rerank"]


def summarise(runs: dict[str, list[list[JobCard]]]) -> dict[str, dict]:
    """Score each mode's result lists against the pool of all modes' results."""
    pools = []
    for i, eq in enumerate(EVAL_QUERIES):
        pooled = {j.id: grade_result(j, eq) for mode in runs for j in runs[mode][i]}
        pools.append(sorted(pooled.values(), reverse=True))

    report = {}
    for mode, results in runs.items():
        ndcgs, recalls, mrrs, hits = [], [], [], 0
        for eq, jobs, pool in zip(EVAL_QUERIES, results, pools):
            grades = [grade_result(j, eq) for j in jobs[:10]]
            ideal = dcg_at_k(pool)
            ndcgs.append(dcg_at_k(grades) / ideal if ideal else 0.0)
            strong = pool.count(3)
            if strong:
                found = grades.count(3)
                hits += found > 0
                recalls.append(found / min(10, strong))
                mrrs.append(1 / (grades.index(3) + 1) if found else 0.0)
        report[mode] = {
            "strong_hit_at_10": round(hits / max(len(recalls), 1), 3),
            "recall_at_10_pooled": round(sum(recalls) / max(len(recalls), 1), 3),
            "mrr_at_10": round(sum(mrrs) / max(len(mrrs), 1), 3),
            "ndcg_at_10_pooled": round(sum(ndcgs) / len(ndcgs), 3),
        }
    return report


def main() -> None:
    runs: dict[str, list[list[JobCard]]] = {m: [] for m in MODES}
    with httpx.Client(timeout=90.0) as client:
        for mode in MODES:
            for eq in EVAL_QUERIES:
                if mode == "hybrid_rerank":
                    time.sleep(6.5)  # Cohere trial limit: 10 requests a minute
                resp = client.post(API, json={
                    "query": eq.query, "role_level": eq.role_level, "location": eq.location,
                    "remote_only": eq.remote_only, "limit": 10, "mode": mode,
                })
                resp.raise_for_status()
                data = resp.json()
                if data.get("degraded"):
                    raise RuntimeError("Embedding unavailable; not scoring a keyword fallback")
                jobs = [JobCard(**j) for j in data["results"]]
                if mode == "hybrid_rerank" and jobs and "rerank" not in jobs[0].score_breakdown:
                    raise RuntimeError("Reranker did not run; not scoring it as hybrid_rerank")
                runs[mode].append(jobs)

    report = summarise(runs)
    print(json.dumps(report, indent=2))
    Path(__file__).with_name("retrieval_api_results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
