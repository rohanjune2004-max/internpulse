import io
import json
import logging

from pypdf import PdfReader

from app.db import get_conn
from app.llm import embed_texts, extract_structured
from app.models import CandidateProfile

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page in reader.pages[:6]:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)[:10000]


async def parse_and_store_resume(user_id: str, pdf_bytes: bytes) -> tuple[CandidateProfile, int]:
    """
    1. Extracts raw text from uploaded PDF.
    2. Converts text -> strict Pydantic CandidateProfile (with validation retries).
    3. Embeds the structured profile and stores both JSON and vector in Postgres `users`.
    """
    raw_text = extract_text_from_pdf(pdf_bytes)
    if len(raw_text.strip()) < 40:
        raise ValueError("Could not extract enough readable text from this PDF. Please upload a text-based PDF resume.")

    prompt = (
        "Extract a structured CandidateProfile from the following resume text. "
        "Include technical skills, target roles, notable projects, graduation year if present, "
        "and a concise 2-3 sentence experience summary.\n\n"
        f"RESUME TEXT:\n{raw_text}"
    )
    profile, attempts = await extract_structured(
        prompt=prompt,
        schema=CandidateProfile,
        system_instruction="Only extract facts grounded in the resume text. Do not hallucinate skills or experience.",
        max_retries=2,
    )

    embed_doc = (
        f"Target Roles: {', '.join(profile.target_roles)}\n"
        f"Skills: {', '.join(profile.skills)}\n"
        f"Summary: {profile.experience_summary}\n"
        f"Projects: {' | '.join(profile.projects[:5])}"
    )
    vec = (await embed_texts([embed_doc], task_type="RETRIEVAL_DOCUMENT", batch_size=1))[0]

    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO users (user_id, profile_json, profile_embedding, updated_at)
                VALUES (%s, %s::jsonb, %s, NOW())
                ON CONFLICT (user_id) DO UPDATE SET
                    profile_json = EXCLUDED.profile_json,
                    profile_embedding = EXCLUDED.profile_embedding,
                    updated_at = NOW()
                """,
                (user_id, json.dumps(profile.model_dump()), vec),
            )
        await conn.commit()

    logger.info("Stored parsed resume for user %s in %d attempt(s)", user_id, attempts)
    return profile, attempts
