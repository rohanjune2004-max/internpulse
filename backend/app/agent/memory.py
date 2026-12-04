import json
import logging
from typing import Any

from app.db import get_conn
from app.llm import embed_query, embed_texts

logger = logging.getLogger(__name__)


async def ensure_user(user_id: str) -> None:
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO users (user_id) VALUES (%s) ON CONFLICT (user_id) DO NOTHING",
                (user_id,),
            )
        await conn.commit()


async def ensure_conversation(conversation_id: str, user_id: str) -> None:
    await ensure_user(user_id)
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO conversations (conversation_id, user_id)
                VALUES (%s, %s)
                ON CONFLICT (conversation_id) DO UPDATE SET updated_at = NOW()
                WHERE conversations.user_id = EXCLUDED.user_id
                RETURNING conversation_id
                """,
                (conversation_id, user_id),
            )
            if await cur.fetchone() is None:
                raise PermissionError("Conversation belongs to another user")
        await conn.commit()


async def load_user_state(user_id: str) -> dict[str, Any]:
    await ensure_user(user_id)
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT profile_json, preferences_json FROM users WHERE user_id = %s",
                (user_id,),
            )
            row = await cur.fetchone()
            profile = (row[0] or {}) if row else {}
            preferences = (row[1] or {}) if row else {}

            await cur.execute(
                """
                SELECT j.id, j.company, j.title, j.location, j.url
                FROM user_interactions ui
                JOIN jobs j ON j.id = ui.job_id
                WHERE ui.user_id = %s AND ui.action = 'save'
                ORDER BY ui.created_at DESC
                LIMIT 20
                """,
                (user_id,),
            )
            saved_jobs = [
                {"id": r[0], "company": r[1], "title": r[2], "location": r[3], "url": r[4]}
                for r in await cur.fetchall()
            ]

            await cur.execute(
                """
                SELECT id, fact, created_at
                FROM user_memories
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT 15
                """,
                (user_id,),
            )
            memories = [
                {"id": r[0], "fact": r[1], "created_at": r[2].isoformat()}
                for r in await cur.fetchall()
            ]

    return {
        "user_id": user_id,
        "profile": profile,
        "preferences": preferences,
        "saved_jobs": saved_jobs,
        "memories": memories,
    }


async def update_user_preferences(
    user_id: str,
    updates: dict[str, Any],
    removals: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """
    Persist structured preference additions, boolean overrides (e.g. remote_only=False),
    and case-insensitive list removals (e.g. removing a company from excluded_companies).
    """
    await ensure_user(user_id)
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT preferences_json FROM users WHERE user_id = %s",
                (user_id,),
            )
            row = await cur.fetchone()
            current = dict(row[0] or {}) if row else {}

            for k, v in updates.items():
                if v is None:
                    continue
                if isinstance(v, list):
                    existing_list = current.get(k) if isinstance(current.get(k), list) else []
                    existing_lower = {str(x).lower() for x in existing_list}
                    merged = list(existing_list)
                    for item in v:
                        if str(item).lower() not in existing_lower:
                            merged.append(item)
                            existing_lower.add(str(item).lower())
                    current[k] = merged
                else:
                    current[k] = v

            if removals:
                for k, to_remove in removals.items():
                    if not to_remove or not isinstance(current.get(k), list):
                        continue
                    remove_set = {str(x).strip().lower() for x in to_remove if str(x).strip()}
                    current[k] = [
                        item for item in current[k] if str(item).strip().lower() not in remove_set
                    ]

            await cur.execute(
                "UPDATE users SET preferences_json = %s::jsonb, updated_at = NOW() WHERE user_id = %s",
                (json.dumps(current), user_id),
            )
        await conn.commit()
    return current


async def save_episodic_memory(user_id: str, fact: str) -> None:
    await ensure_user(user_id)
    vec = (await embed_texts([fact], task_type="RETRIEVAL_DOCUMENT", batch_size=1))[0]
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO user_memories (user_id, fact, embedding) VALUES (%s, %s, %s)",
                (user_id, fact.strip(), vec),
            )
        await conn.commit()


async def recall_episodic_memories(user_id: str, query: str, limit: int = 5) -> list[str]:
    """Retrieve the most semantically relevant long-term memory facts for this turn."""
    try:
        qvec = await embed_query(query)
    except Exception:
        return []

    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT fact
                FROM user_memories
                WHERE user_id = %s AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (user_id, qvec, limit),
            )
            return [r[0] for r in await cur.fetchall()]


async def load_recent_messages(conversation_id: str, limit: int = 12) -> list[dict[str, Any]]:
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT role, content, tool_calls
                FROM (
                    SELECT id, role, content, tool_calls, created_at
                    FROM messages
                    WHERE conversation_id = %s
                    ORDER BY id DESC
                    LIMIT %s
                ) sub
                ORDER BY id ASC
                """,
                (conversation_id, limit),
            )
            return [
                {"role": r[0], "content": r[1], "tool_calls": r[2] or []}
                for r in await cur.fetchall()
            ]


async def append_message(
    conversation_id: str,
    role: str,
    content: str,
    tool_calls: list[dict] | None = None,
) -> None:
    async with get_conn() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO messages (conversation_id, role, content, tool_calls)
                VALUES (%s, %s, %s, %s::jsonb)
                """,
                (conversation_id, role, content, json.dumps(tool_calls or [])),
            )
        await conn.commit()
