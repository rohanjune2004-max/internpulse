"""Signed guest sessions: the server issues the user_id and an HMAC token proving ownership."""

import hashlib
import hmac
import logging
import secrets
import uuid

from fastapi import HTTPException

from app.config import get_settings

logger = logging.getLogger(__name__)
_fallback_secret = secrets.token_hex(32)


def _secret() -> bytes:
    configured = get_settings().session_secret
    if not configured:
        logger.warning("SESSION_SECRET is not set; sessions will reset on every restart")
    return (configured or _fallback_secret).encode()


def sign(user_id: str) -> str:
    return hmac.new(_secret(), user_id.encode(), hashlib.sha256).hexdigest()


def new_session() -> dict[str, str]:
    user_id = f"guest-{uuid.uuid4().hex}"
    return {"user_id": user_id, "token": sign(user_id)}


def require_user(user_id: str, authorization: str | None) -> None:
    token = (authorization or "").removeprefix("Bearer ").strip()
    if not token or not hmac.compare_digest(token.encode(), sign(user_id).encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing session token")
