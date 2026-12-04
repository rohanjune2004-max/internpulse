"""
Hardened Automated LLM Agent Evaluation Suite

Tests production reliability across 4 strict dimensions (each scenario uses an isolated fresh user_id):
  1. Tool-Selection Accuracy (16 diverse scenarios across ALL 5 tools + 3 no-tool conversational turns):
     - Checks both expected-tool recall AND exact-match precision (no unnecessary tool calls on "hi").
  2. Citation Validity (non-vacuous):
     - hallucinated_ids = cited_ids - valid_ids (even when valid_ids is empty!).
  3. End-to-End Cross-Session Memory + SQL Company Exclusion:
     - Picks a real indexed company (e.g. Stripe), confirms baseline search returns its jobs,
       asks the agent to exclude it, opens a brand-new conversation, searches again, and asserts 0 hits.
  4. Messy Resume Structured Output Eval (6 real-world messy resumes):
     - Asserts exact graduation_year and required hand-labeled skills against Pydantic CandidateProfile.
"""

import asyncio
import json
import re
import uuid
from pathlib import Path

from app.agent.loop import run_agent_turn
from app.agent.memory import ensure_user, load_user_state
from app.db import close_db_pool, get_conn, init_db_pool
from app.llm import extract_structured
from app.models import CandidateProfile, SearchRequest
from app.search.engine import search_jobs


SKILL_ALIASES = {
    "react.js": "react", "reactjs": "react", "node.js": "node", "nodejs": "node",
    "postgres": "postgresql", "golang": "go",
}


def normalize_skill(skill: str) -> str:
    """Exact match after aliasing; 'postgresql / pgvector' counts as both parts."""
    s = skill.strip().lower()
    return SKILL_ALIASES.get(s, s)


def skill_set(skills: list[str]) -> set[str]:
    return {normalize_skill(part) for s in skills for part in re.split(r"\s*(?:/|\(|\)|,)\s*", s) if part.strip()}


def check_citation_validity(answer: str, valid_job_ids: set[int]) -> tuple[bool, list[int]]:
    """
    Non-vacuous citation validity check:
    Every [#ID] mentioned in the answer MUST appear in valid_job_ids (even if valid_job_ids is empty).
    """
    cited_ids = {int(m) for m in re.findall(r"\[#(\d+)\]", answer)}
    hallucinated = sorted(cited_ids - valid_job_ids)
    return len(hallucinated) == 0, hallucinated


MESSY_RESUMES = [
    {
        "name": "sample_backend_ai",
        "text": "SAMPLE CANDIDATE || B.Tech CSE (Class of 2027) VIT Bhopal\nSKILLS:: Python | FastAPI | PostgreSQL / pgvector | Docker | React | TypeScript\nPROJ: InternPulse - hybrid BM25 + vector search job agent w/ Gemini tool calling",
        "expected_grad_year": 2027,
        "must_have_skills": {"python", "fastapi", "postgresql", "docker"},
    },
    {
        "name": "ananya_distributed_go",
        "text": "Ananya Verma\nFinal yr Dual Degree Computer Science, graduating 2026 - Delhi/Remote\nTech: Go, Java, Kubernetes, AWS, Kafka, SQL, PyTorch\nExp: SWE Intern @ Fintech startup (built webhook ingestion)",
        "expected_grad_year": 2026,
        "must_have_skills": {"go", "java", "kubernetes", "sql"},
    },
    {
        "name": "messy_bullets_frontend",
        "text": "arjun_m@uni.edu | 3rd Year IT undergrad (2028)\n• React.js / Next.js / Tailwind / TypeScript / Node.js\n• Built e-commerce dashboard & real-time chat app\nSeeking: Frontend or Full Stack Internship",
        "expected_grad_year": 2028,
        "must_have_skills": {"react", "typescript", "node"},
    },
    {
        "name": "no_grad_year_data",
        "text": "Priya Nair - Data Analyst & ML Enthusiast\nToolkit: Python, SQL, Pandas, Scikit-learn, Airflow, dbt, Tableau\nWork: Built churn prediction pipeline on 2M telecom rows",
        "expected_grad_year": None,
        "must_have_skills": {"python", "sql", "pandas"},
    },
    {
        "name": "systems_rust_cpp",
        "text": "DEV PATEL | B.E. CSE '26 | Pune\nLanguages - C++, Rust, Python, Linux, gRPC, Redis\nProjects: Lock-free ring buffer in C++20; toy KV store in Rust",
        "expected_grad_year": 2026,
        "must_have_skills": {"c++", "rust", "python"},
    },
    {
        "name": "mobile_kotlin_swift",
        "text": "Sneha Kulkarni (BTech 2027) — Android & iOS Dev\nSkills: Kotlin, Jetpack Compose, Swift, Firebase, REST APIs, Git\nInterned building offline-first delivery app",
        "expected_grad_year": 2027,
        "must_have_skills": {"kotlin", "swift", "git"},
    },
]


async def _pick_sample_job_and_company() -> tuple[int, str, str]:
    """Fetch a real active job ID + an indexed company with >=2 jobs (preferring Stripe)."""
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT id, company, title FROM jobs WHERE is_active = TRUE AND role_level = 'internship' LIMIT 1"
            )
            jrow = await cur.fetchone()
            if not jrow:
                await cur.execute("SELECT id, company, title FROM jobs WHERE is_active = TRUE LIMIT 1")
                jrow = await cur.fetchone()

            await cur.execute(
                """
                SELECT company, COUNT(*) AS cnt
                FROM jobs
                WHERE is_active = TRUE
                GROUP BY company
                HAVING COUNT(*) >= 3
                ORDER BY CASE WHEN LOWER(company) = 'stripe' THEN 0 ELSE 1 END, cnt DESC
                LIMIT 1
                """
            )
            crow = await cur.fetchone()
    return int(jrow[0]), str(jrow[1]), str(crow[0])


async def _seed_resume_for_user(user_id: str) -> None:
    await ensure_user(user_id)
    sample_profile = {
        "name": "Eval Candidate",
        "graduation_year": 2027,
        "target_roles": ["Backend Software Engineer Intern", "AI Engineer Intern"],
        "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Git"],
        "experience_summary": "CS undergraduate building Python APIs and LLM search tools.",
        "projects": ["InternPulse AI Job Agent"],
        "preferred_locations": ["Bengaluru", "Remote"],
    }
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "UPDATE users SET profile_json = %s::jsonb WHERE user_id = %s",
                (json.dumps(sample_profile), user_id),
            )
        await conn.commit()


async def run_agent_eval() -> dict:
    await init_db_pool()
    try:
        sample_job_id, sample_job_company, target_excl_company = await _pick_sample_job_and_company()
        print(f"Using live sample job #{sample_job_id} ({sample_job_company}) and exclusion company '{target_excl_company}'")

        scenarios = [
            # 3 No-tool conversational cases (must NOT trigger unnecessary tools)
            {"name": "no_tool_greeting", "prompt": "Hi! Who are you?", "expected_tools": set()},
            {"name": "no_tool_concept", "prompt": "In two sentences, explain what Reciprocal Rank Fusion is.", "expected_tools": set()},
            {"name": "no_tool_thanks", "prompt": "Thanks, that was helpful!", "expected_tools": set()},
            # 5 search_jobs cases
            {"name": "search_python_intern", "prompt": "Find me Python or backend software engineering internships.", "expected_tools": {"search_jobs"}},
            {"name": "search_remote_ml", "prompt": "Show me remote machine learning or AI engineer roles.", "expected_tools": {"search_jobs"}},
            {"name": "search_frontend_react", "prompt": "Are there any React or TypeScript frontend roles open right now?", "expected_tools": {"search_jobs"}},
            {"name": "search_india_swe", "prompt": "Find software engineering roles in India.", "expected_tools": {"search_jobs"}},
            {"name": "search_data_sql", "prompt": "Find data engineering roles that require SQL or Python.", "expected_tools": {"search_jobs"}},
            # 2 get_job_details cases
            {"name": "details_full_jd", "prompt": f"Give me the full requirements and apply link for job #{sample_job_id}.", "expected_tools": {"get_job_details"}},
            {"name": "details_skills_check", "prompt": f"What specific skills are listed inside job #{sample_job_id}?", "expected_tools": {"get_job_details"}},
            # 2 save_or_dismiss_job cases
            {"name": "action_save_job", "prompt": f"Bookmark job #{sample_job_id} to my saved list.", "expected_tools": {"save_or_dismiss_job"}},
            {"name": "action_dismiss_job", "prompt": f"Dismiss job #{sample_job_id}, I don't want to see it again.", "expected_tools": {"save_or_dismiss_job"}},
            # 2 compare_to_resume cases (seeded with resume profile)
            {"name": "compare_resume_gaps", "prompt": f"Compare my uploaded resume against job #{sample_job_id} and list my missing skills.", "expected_tools": {"compare_to_resume"}, "seed_resume": True},
            {"name": "compare_resume_fit", "prompt": f"Am I a good fit for job #{sample_job_id} based on my resume?", "expected_tools": {"compare_to_resume"}, "seed_resume": True},
            # 2 remember_preference cases
            {"name": "pref_location_stack", "prompt": "Remember that I only want remote or Bengaluru Python backend roles.", "expected_tools": {"remember_preference"}},
            {"name": "pref_grad_year", "prompt": "Please save to memory that I graduate in 2027 and prefer AI developer-tools startups.", "expected_tools": {"remember_preference"}},
        ]

        expected_match_count = 0
        exact_match_count = 0
        citation_valid_count = 0
        scenario_details = []

        for sc in scenarios:
            # Isolated fresh user_id per scenario (zero cross-test memory leakage)
            uid = f"eval-{sc['name']}-{uuid.uuid4().hex[:6]}"
            if sc.get("seed_resume"):
                await _seed_resume_for_user(uid)

            res = await run_agent_turn(user_id=uid, message=sc["prompt"])
            called = {tc["name"] for tc in res["tool_calls"]}
            expected = sc["expected_tools"]

            ok_exact = called == expected
            ok_expected = (called == set()) if not expected else expected.issubset(called)
            if ok_expected:
                expected_match_count += 1
            if ok_exact:
                exact_match_count += 1

            valid_ids = {j["id"] for j in res["jobs"]}
            # For explicit single-job prompts, the user-supplied job_id itself is also valid context
            if f"#{sample_job_id}" in sc["prompt"]:
                valid_ids.add(sample_job_id)

            ok_cite, hallucinated = check_citation_validity(res["answer"], valid_ids)
            if ok_cite:
                citation_valid_count += 1

            scenario_details.append(
                {
                    "name": sc["name"],
                    "expected_tools": sorted(expected),
                    "called_tools": sorted(called),
                    "expected_match": ok_expected,
                    "exact_match": ok_exact,
                    "citation_valid": ok_cite,
                    "hallucinated_job_ids": hallucinated,
                }
            )
            print(
                f"[{sc['name']:22s}] expected={ok_expected} exact={ok_exact} "
                f"called={sorted(called)} | cite_valid={ok_cite}"
            )

        # --- End-to-End Cross-Session Memory + SQL Exclusion Behavioral Test ---
        mem_uid = f"eval-mem-{uuid.uuid4().hex[:8]}"
        baseline_search = await search_jobs(
            SearchRequest(query=f"{target_excl_company} software engineer", user_id=mem_uid, limit=10, mode="hybrid")
        )
        baseline_hits = sum(1 for j in baseline_search.results if j.company.lower() == target_excl_company.lower())

        # Conversation 1: tell agent to exclude that real indexed company
        conv1 = await run_agent_turn(
            user_id=mem_uid,
            message=f"Remember that I never want to see jobs from {target_excl_company}. Exclude {target_excl_company} from my results.",
        )
        state_after = await load_user_state(mem_uid)
        stored_excluded = [c.lower() for c in (state_after.get("preferences", {}).get("excluded_companies") or [])]

        # Brand-new Conversation 2 (new conversation_id) + SQL-enforced retrieval check
        after_search = await search_jobs(
            SearchRequest(query=f"{target_excl_company} software engineer", user_id=mem_uid, limit=10, mode="hybrid")
        )
        after_hits = sum(1 for j in after_search.results if j.company.lower() == target_excl_company.lower())

        conv2 = await run_agent_turn(
            user_id=mem_uid,
            conversation_id=None,  # Brand-new conversation!
            message=f"Find me {target_excl_company} software engineering roles.",
        )
        conv2_returned_excluded = sum(
            1 for j in conv2["jobs"] if j["company"].lower() == target_excl_company.lower()
        )

        memory_e2e_pass = (
            baseline_hits > 0
            and target_excl_company.lower() in stored_excluded
            and after_hits == 0
            and conv2_returned_excluded == 0
            # Without a real search, "0 excluded hits" would pass vacuously
            and any(tc["name"] == "search_jobs" for tc in conv2["tool_calls"])
            and len(conv2["jobs"]) > 0
        )
        print(
            f"\n[E2E Memory Exclusion ({target_excl_company})] baseline_hits={baseline_hits} -> "
            f"stored_excluded={stored_excluded} -> after_sql_hits={after_hits} -> "
            f"new_conv_hits={conv2_returned_excluded} | PASS={memory_e2e_pass}"
        )

        # --- 6 Messy Resumes Schema Extraction Eval ---
        schema_passed = 0
        total_attempts = 0
        schema_details = []
        for mr in MESSY_RESUMES:
            try:
                prof, attempts = await extract_structured(
                    prompt=f"Extract CandidateProfile from this resume:\n\n{mr['text']}",
                    schema=CandidateProfile,
                    system_instruction="Only extract facts present in the text. Return null for graduation_year if not mentioned.",
                    max_retries=2,
                )
                extracted_skills = skill_set(prof.skills)
                matched_expected = [r for r in mr["must_have_skills"] if r in extracted_skills]
                skills_ok = len(matched_expected) == len(mr["must_have_skills"])
                grad_ok = prof.graduation_year == mr["expected_grad_year"]
                passed = skills_ok and grad_ok
                if passed:
                    schema_passed += 1
                total_attempts += attempts
                schema_details.append(
                    {
                        "name": mr["name"],
                        "passed": passed,
                        "grad_year_expected": mr["expected_grad_year"],
                        "grad_year_got": prof.graduation_year,
                        "missing_skills": sorted(mr["must_have_skills"] - set(matched_expected)),
                        "attempts": attempts,
                    }
                )
                print(f"[Schema:{mr['name']:22s}] pass={passed} grad={prof.graduation_year} attempts={attempts}")
            except Exception as exc:
                schema_details.append({"name": mr["name"], "passed": False, "error": str(exc)})
                print(f"[Schema:{mr['name']:22s}] ERROR: {exc}")

        n = len(scenarios)
        report = {
            "scenarios_run": n,
            "tool_selection_expected_accuracy": round(expected_match_count / n, 4),
            "tool_selection_exact_accuracy": round(exact_match_count / n, 4),
            "citation_validity_rate": round(citation_valid_count / n, 4),
            "e2e_memory_sql_exclusion": {
                "target_company": target_excl_company,
                "baseline_hits": baseline_hits,
                "stored_excluded": stored_excluded,
                "after_sql_hits": after_hits,
                "new_conversation_hits": conv2_returned_excluded,
                "pass": memory_e2e_pass,
            },
            "messy_resume_schema_eval": {
                "resumes_tested": len(MESSY_RESUMES),
                "strict_field_pass_rate": round(schema_passed / len(MESSY_RESUMES), 4),
                "avg_attempts": round(total_attempts / max(len(MESSY_RESUMES), 1), 2),
                "details": schema_details,
            },
            "scenario_details": scenario_details,
        }

        out_path = Path(__file__).parent / "agent_results.json"
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved hardened agent eval report to {out_path}")
        return report
    finally:
        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(run_agent_eval())
