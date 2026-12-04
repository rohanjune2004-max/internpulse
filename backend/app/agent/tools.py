import logging
from typing import Any

from google.genai import types

from app.agent.memory import ensure_user, load_user_state, save_episodic_memory, update_user_preferences
from app.db import get_conn
from app.models import SearchRequest
from app.search.engine import get_job_by_id, search_jobs

logger = logging.getLogger(__name__)


AGENT_TOOL_DECLARATIONS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="search_jobs",
                description=(
                    "Search live, active startup jobs and internships using hybrid semantic + keyword search, "
                    "neural reranking, and user personalization. Always use this before recommending jobs."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="Natural language search query describing role, skills, or domain.",
                        ),
                        "role_level": types.Schema(
                            type=types.Type.STRING,
                            description="Filter by level: 'internship', 'new_grad', 'junior', 'mid_senior', or 'all'.",
                        ),
                        "location": types.Schema(
                            type=types.Type.STRING,
                            description="Optional city/country filter (e.g., 'Bengaluru', 'India', 'San Francisco').",
                        ),
                        "remote_only": types.Schema(
                            type=types.Type.BOOLEAN,
                            description="Set true if user specifically asked for remote roles only.",
                        ),
                        "limit": types.Schema(
                            type=types.Type.INTEGER,
                            description="Number of jobs to return (default 8, max 15).",
                        ),
                    },
                    required=["query"],
                ),
            ),
            types.FunctionDeclaration(
                name="get_job_details",
                description=(
                    "Fetch the full description, structured requirements, and direct application URL for a specific job ID. "
                    "Use this before answering specific questions about a job so you never hallucinate details."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "job_id": types.Schema(
                            type=types.Type.INTEGER,
                            description="Numeric job ID returned by search_jobs.",
                        ),
                    },
                    required=["job_id"],
                ),
            ),
            types.FunctionDeclaration(
                name="save_or_dismiss_job",
                description=(
                    "Save (bookmark) or dismiss a job for the user. This persists in Postgres and updates "
                    "future personalized search ranking."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "job_id": types.Schema(type=types.Type.INTEGER, description="Numeric job ID."),
                        "action": types.Schema(
                            type=types.Type.STRING,
                            description="Either 'save' or 'dismiss'.",
                        ),
                    },
                    required=["job_id", "action"],
                ),
            ),
            types.FunctionDeclaration(
                name="compare_to_resume",
                description=(
                    "Compare the user's uploaded resume profile against a specific job ID to identify "
                    "matching skills, missing gaps, and fit assessment."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "job_id": types.Schema(type=types.Type.INTEGER, description="Numeric job ID."),
                    },
                    required=["job_id"],
                ),
            ),
            types.FunctionDeclaration(
                name="remember_preference",
                description=(
                    "Persist a user preference or career fact across future sessions (e.g., target city, "
                    "target roles, remote-only preference, companies to avoid, or tech stack focus)."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "fact": types.Schema(
                            type=types.Type.STRING,
                            description="Clear 1-sentence factual memory to remember about the user.",
                        ),
                        "preferred_roles": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                            description="Optional list of target roles.",
                        ),
                        "preferred_locations": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                            description="Optional list of preferred cities/countries.",
                        ),
                        "remote_only": types.Schema(
                            type=types.Type.BOOLEAN,
                            description="Optional boolean if user only wants remote roles.",
                        ),
                        "excluded_companies": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                            description="Optional list of companies to hide/exclude from search results.",
                        ),
                        "remove_excluded_companies": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                            description="Optional list of previously excluded companies to re-include (remove from excluded_companies).",
                        ),
                        "remove_preferred_locations": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                            description="Optional list of locations to remove from preferred_locations.",
                        ),
                    },
                    required=["fact"],
                ),
            ),
        ]
    )
]


async def execute_tool(user_id: str, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[dict]]:
    """
    Execute a tool call deterministically and return (tool_result_dict, surfaced_job_cards).
    """
    args = args or {}

    if name == "search_jobs":
        remote_arg = args.get("remote_only")
        req = SearchRequest(
            query=str(args.get("query", "")).strip() or "software engineer internship",
            user_id=user_id,
            role_level=args.get("role_level"),
            location=args.get("location"),
            remote_only=bool(remote_arg) if remote_arg is not None else None,
            limit=min(max(int(args.get("limit", 8)), 1), 15),
            mode="hybrid",
        )
        res = await search_jobs(req)
        cards = [j.model_dump(mode="json") for j in res.results]
        compact_for_llm = [
            {
                "id": j.id,
                "company": j.company,
                "title": j.title,
                "location": j.location,
                "is_remote": j.is_remote,
                "role_level": j.role_level,
                "skills": j.skills[:8],
                "summary": j.summary[:220],
                "url": j.url,
                "score": j.score,
            }
            for j in res.results
        ]
        return {
            "total_returned": len(compact_for_llm),
            "latency_ms": res.latency_ms,
            "jobs": compact_for_llm,
        }, cards

    if name == "get_job_details":
        job_id = int(args["job_id"])
        job = await get_job_by_id(job_id)
        if not job:
            return {"error": f"Job ID {job_id} was not found."}, []
        return {
            "id": job.id,
            "company": job.company,
            "title": job.title,
            "location": job.location,
            "is_remote": job.is_remote,
            "role_level": job.role_level,
            "url": job.url,
            "skills": job.skills,
            "structured_reqs": job.structured_reqs,
            "description_excerpt": job.description_text[:3500],
        }, [job.model_dump(mode="json", exclude={"description_text", "structured_reqs"})]

    if name == "save_or_dismiss_job":
        job_id = int(args["job_id"])
        action = str(args.get("action", "")).lower().strip()
        if action not in ("save", "dismiss"):
            return {"error": "action must be 'save' or 'dismiss'"}, []
        await ensure_user(user_id)
        opposite = "dismiss" if action == "save" else "save"
        async with get_conn() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM user_interactions WHERE user_id = %s AND job_id = %s AND action = %s",
                    (user_id, job_id, opposite),
                )
                await cur.execute(
                    """
                    INSERT INTO user_interactions (user_id, job_id, action)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (user_id, job_id, action) DO NOTHING
                    """,
                    (user_id, job_id, action),
                )
            await conn.commit()
        return {"status": "ok", "job_id": job_id, "action": action}, []

    if name == "compare_to_resume":
        job_id = int(args["job_id"])
        job = await get_job_by_id(job_id)
        if not job:
            return {"error": f"Job ID {job_id} was not found."}, []
        user_state = await load_user_state(user_id)
        profile = user_state.get("profile") or {}
        if not profile:
            return {
                "error": "No resume uploaded yet. Ask the user to upload their PDF resume using the Resume button first.",
                "job_title": job.title,
                "company": job.company,
            }, []

        cand_skills = {s.lower() for s in (profile.get("skills") or [])}
        job_skills = job.skills or []
        matched = [s for s in job_skills if s.lower() in cand_skills]
        missing = [s for s in job_skills if s.lower() not in cand_skills]

        return {
            "job": {
                "id": job.id,
                "company": job.company,
                "title": job.title,
                "role_level": job.role_level,
                "skills_required": job_skills,
                "description_excerpt": job.description_text[:2000],
            },
            "candidate_profile": profile,
            "matched_skills": matched,
            "missing_skills": missing,
        }, []

    if name == "remember_preference":
        fact = str(args.get("fact", "")).strip()
        updates = {
            "preferred_roles": args.get("preferred_roles"),
            "preferred_locations": args.get("preferred_locations"),
            "remote_only": args.get("remote_only"),
            "excluded_companies": args.get("excluded_companies"),
        }
        removals = {
            "excluded_companies": args.get("remove_excluded_companies") or [],
            "preferred_locations": args.get("remove_preferred_locations") or [],
        }
        updated_prefs = await update_user_preferences(user_id, updates, removals=removals)
        if fact:
            await save_episodic_memory(user_id, fact)
        return {
            "status": "saved",
            "fact": fact,
            "stored_preferences": updated_prefs,
        }, []

    return {"error": f"Unknown tool: {name}"}, []
