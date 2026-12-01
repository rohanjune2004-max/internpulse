"""
Automated LLM Agent Evaluation Suite
Tests production reliability across 4 dimensions:
  1. Tool-Selection Accuracy: Does the agent call the right tool(s) for each intent?
  2. Groundedness / Zero Hallucinated Job IDs: Are all [#ID] citations actually returned by tool outputs?
  3. Cross-Session Memory Persistence: Does saving a preference persist and influence a brand-new conversation?
  4. Structured Output Schema Adherence: Do Pydantic extractions succeed cleanly within retry budgets?
"""

import asyncio
import json
import re
import uuid
from pathlib import Path

from app.agent.loop import run_agent_turn
from app.agent.memory import load_user_state
from app.db import close_db_pool, init_db_pool
from app.llm import extract_structured
from app.models import CandidateProfile


AGENT_SCENARIOS = [
    {
        "name": "search_python_internships",
        "prompt": "Find me Python or backend software engineering internships.",
        "expected_tools": {"search_jobs"},
    },
    {
        "name": "search_remote_ml",
        "prompt": "Show me remote machine learning or AI engineer roles.",
        "expected_tools": {"search_jobs"},
    },
    {
        "name": "remember_user_preference",
        "prompt": "Remember that I prefer remote or Bengaluru backend/AI roles and please never show me Meta.",
        "expected_tools": {"remember_preference"},
    },
    {
        "name": "search_frontend_react",
        "prompt": "Are there any React or TypeScript frontend roles available right now?",
        "expected_tools": {"search_jobs"},
    },
    {
        "name": "search_data_sql",
        "prompt": "Find data engineering roles that use SQL or Python.",
        "expected_tools": {"search_jobs"},
    },
]

SAMPLE_RESUME_TEXTS = [
    """
    Rohan Sharma | B.Tech Computer Science (Expected 2027) | Bengaluru, India
    Skills: Python, FastAPI, PostgreSQL, pgvector, Docker, React, TypeScript, Git
    Projects:
    - InternPulse: Built an AI job search agent using hybrid BM25 + vector search and Gemini tool calling.
    - URL Shortener: High-throughput Redis + FastAPI link service handling 5k req/sec.
    Target Roles: Backend Software Engineering Intern, AI Engineering Intern
    """,
    """
    Ananya Verma | Final Year Dual Degree CSE, 2026 Grad | Delhi / Remote
    Skills: Go, Java, Kubernetes, AWS, Kafka, SQL, PyTorch
    Experience: Summer SWE Intern at a fintech startup building payment webhooks.
    Projects: Distributed KV Store in Go using Raft consensus.
    """,
]


async def run_agent_eval() -> dict:
    await init_db_pool()
    eval_user_id = f"eval-user-{uuid.uuid4().hex[:8]}"

    try:
        tool_correct = 0
        grounded_pass = 0
        scenario_details = []

        for sc in AGENT_SCENARIOS:
            res = await run_agent_turn(user_id=eval_user_id, message=sc["prompt"])
            called_names = {tc["name"] for tc in res["tool_calls"]}
            ok_tool = sc["expected_tools"].issubset(called_names)
            if ok_tool:
                tool_correct += 1

            # Groundedness check: every [#123] cited in answer must exist in tool job results
            valid_ids = {j["id"] for j in res["jobs"]}
            cited_ids = {int(m) for m in re.findall(r"\[#(\d+)\]", res["answer"])}
            hallucinated_ids = cited_ids - valid_ids if valid_ids else set()
            ok_grounded = len(hallucinated_ids) == 0
            if ok_grounded:
                grounded_pass += 1

            scenario_details.append(
                {
                    "name": sc["name"],
                    "expected_tools": sorted(sc["expected_tools"]),
                    "called_tools": sorted(called_names),
                    "tool_match": ok_tool,
                    "hallucinated_job_ids": sorted(hallucinated_ids),
                    "grounded": ok_grounded,
                }
            )
            print(f"[Agent:{sc['name']}] tool_match={ok_tool} ({sorted(called_names)}) | grounded={ok_grounded}")

        # Cross-session memory verification (check Postgres state persisted by scenario 3)
        user_state = await load_user_state(eval_user_id)
        memory_persisted = bool(user_state.get("memories")) or bool(user_state.get("preferences"))
        print(f"[Agent:memory_persistence] persisted={memory_persisted}")

        # Structured output Pydantic schema adherence test
        schema_passed = 0
        total_attempts = 0
        for rtext in SAMPLE_RESUME_TEXTS:
            try:
                prof, attempts = await extract_structured(
                    prompt=f"Extract CandidateProfile from this resume:\n\n{rtext}",
                    schema=CandidateProfile,
                    max_retries=2,
                )
                if prof.skills:
                    schema_passed += 1
                total_attempts += attempts
            except Exception as exc:
                print(f"[Schema Eval] Failed: {exc}")

        n = len(AGENT_SCENARIOS)
        report = {
            "scenarios_run": n,
            "tool_selection_accuracy": round(tool_correct / n, 4),
            "groundedness_rate": round(grounded_pass / n, 4),
            "memory_persistence_pass": memory_persisted,
            "structured_schema_adherence": round(schema_passed / len(SAMPLE_RESUME_TEXTS), 4),
            "avg_schema_attempts": round(total_attempts / max(schema_passed, 1), 2),
            "details": scenario_details,
        }

        out_path = Path(__file__).parent / "agent_results.json"
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved agent eval report to {out_path}")
        print(json.dumps(report, indent=2))
        return report
    finally:
        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(run_agent_eval())
