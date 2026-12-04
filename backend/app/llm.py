import asyncio
import json
import logging
import re
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_client: genai.Client | None = None


def get_genai_client() -> genai.Client:
    global _client
    if _client is None:
        settings = get_settings()
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to backend/.env")
        _client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=25_000),
        )
    return _client


async def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 25,
    max_attempts: int = 5,
) -> list[list[float]]:
    """
    Generate normalized dense embeddings in batches using Gemini's embedding model.
    Respects free-tier TPM rate limits by parsing retryDelay from 429 responses.
    """
    if not texts:
        return []

    settings = get_settings()
    client = get_genai_client()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = [t[:1500] if t else " " for t in texts[i : i + batch_size]]
        for attempt in range(max_attempts):
            try:
                response = await asyncio.to_thread(
                    client.models.embed_content,
                    model=settings.gemini_embed_model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=settings.embedding_dim,
                    ),
                )
                for emb in response.embeddings:
                    all_embeddings.append(list(emb.values))
                break
            except Exception as exc:
                if attempt == max_attempts - 1:
                    raise
                msg = str(exc)
                delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                if delay_match:
                    wait_s = min(float(delay_match.group(1)) + 2.0, 65.0)
                elif "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    wait_s = 32.0
                else:
                    wait_s = float(2 ** (attempt + 1))
                logger.warning("Embedding batch %d hit rate/transient error, sleeping %.1fs...", i // batch_size + 1, wait_s)
                await asyncio.sleep(wait_s)

    return all_embeddings


async def embed_query(text: str) -> list[float]:
    # User-facing path: fail fast so search can fall back to keywords instead of sleeping on retries
    vectors = await asyncio.wait_for(
        embed_texts([text], task_type="RETRIEVAL_QUERY", batch_size=1, max_attempts=1),
        timeout=8.0,
    )
    return vectors[0]


FALLBACK_CHAT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
]


async def generate_with_fallback(
    contents,
    config: types.GenerateContentConfig,
    primary_model: str | None = None,
):
    """
    Call Gemini generate_content with hard timeout + automatic retry + model fallback on 429/503/timeout.
    """
    settings = get_settings()
    client = get_genai_client()
    primary = primary_model or settings.gemini_chat_model
    models = [primary] + [m for m in FALLBACK_CHAT_MODELS if m != primary]

    last_exc: Exception | None = None
    for model_name in models:
        for attempt in range(2):
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(
                        client.models.generate_content,
                        model=model_name,
                        contents=contents,
                        config=config,
                    ),
                    timeout=28.0,
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if (
                    isinstance(exc, asyncio.TimeoutError)
                    or "503" in msg
                    or "504" in msg
                    or "429" in msg
                    or "UNAVAILABLE" in msg
                    or "DEADLINE_EXCEEDED" in msg
                    or "RESOURCE_EXHAUSTED" in msg
                    or "timed out" in msg.lower()
                ):
                    logger.warning("Model %s transient/timeout error (%s), trying fallback...", model_name, msg[:120])
                    await asyncio.sleep(1.0)
                    break
                if "404" in msg or "NOT_FOUND" in msg:
                    logger.warning("Model %s unavailable (404), switching to next fallback...", model_name)
                    break
                raise
    raise RuntimeError(f"All Gemini chat models failed: {last_exc}")


async def extract_structured(
    prompt: str,
    schema: type[T],
    system_instruction: str | None = None,
    max_retries: int = 2,
) -> tuple[T, int]:
    """
    Generate a strict Pydantic-validated structured output from Gemini.
    Returns (validated_model, attempts_used).
    On ValidationError or JSONDecodeError, feeds the exact error back to the LLM to self-correct.
    """
    current_prompt = prompt
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 2):
        try:
            response = await generate_with_fallback(
                contents=current_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            raw_text = (response.text or "").strip()
            parsed_json = json.loads(raw_text)
            validated = schema.model_validate(parsed_json)
            return validated, attempt
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            logger.warning(
                "Structured output validation failed (attempt %s/%s): %s",
                attempt,
                max_retries + 1,
                exc,
            )
            current_prompt = (
                f"{prompt}\n\n"
                f"PREVIOUS OUTPUT FAILED VALIDATION WITH ERROR:\n{exc}\n"
                "Fix the JSON so it strictly matches the required schema."
            )
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries + 1:
                raise
            await asyncio.sleep(2**attempt)

    raise RuntimeError(f"Structured extraction failed after {max_retries + 1} attempts: {last_error}")
