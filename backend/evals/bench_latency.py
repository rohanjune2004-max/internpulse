"""
Warm Production Latency Benchmark
Measures server-side search latency_ms (p50, p95, mean) directly against the deployed
Render US-East API (co-located near Neon us-east-2) over N warm requests after warmup.
"""

import asyncio
import json
import math
from pathlib import Path

import httpx

LIVE_API = "https://internpulse-tdqw.onrender.com/api/search"
QUERIES = [
    "python backend software engineer internship",
    "machine learning ai engineer llm agents",
    "frontend react typescript engineer",
    "distributed systems infrastructure golang rust",
    "data engineer sql pipeline spark",
    "remote backend software engineer",
    "database storage engine postgres internals",
    "search ranking recommendation systems ml",
    "full stack engineer startup",
    "devops site reliability kubernetes aws",
]


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, int(math.ceil((p / 100.0) * len(s))) - 1)
    return round(s[max(0, idx)], 1)


async def run_latency_bench(n_requests: int = 50, mode: str = "hybrid") -> dict:
    async with httpx.AsyncClient(timeout=45.0) as client:
        # Warmup (wakes free-tier Render container + warms Postgres pool)
        print("Warming up Render US-East backend...")
        for _ in range(3):
            await client.post(LIVE_API, json={"query": QUERIES[0], "mode": mode, "limit": 10})

        server_latencies: list[float] = []
        for i in range(n_requests):
            q = QUERIES[i % len(QUERIES)]
            resp = await client.post(LIVE_API, json={"query": q, "mode": mode, "limit": 10})
            resp.raise_for_status()
            data = resp.json()
            server_latencies.append(float(data["latency_ms"]))

    result = {
        "endpoint": LIVE_API,
        "region": "Render Virginia (us-east) -> Neon Ohio (us-east-2)",
        "mode": mode,
        "warm_requests": len(server_latencies),
        "p50_ms": pct(server_latencies, 50),
        "p95_ms": pct(server_latencies, 95),
        "mean_ms": round(sum(server_latencies) / len(server_latencies), 1),
        "min_ms": round(min(server_latencies), 1),
        "max_ms": round(max(server_latencies), 1),
    }
    out_path = Path(__file__).parent / "latency_results.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    asyncio.run(run_latency_bench())
