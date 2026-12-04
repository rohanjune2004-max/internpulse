from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


# --- Structured LLM Outputs (Validated with Pydantic + retry on failure) ---


class StructuredJobRequirements(BaseModel):
    """Extracted from raw HTML/text job descriptions into a strict, queryable schema."""

    role_level: Literal["internship", "new_grad", "junior", "mid_senior", "unknown"] = "unknown"
    skills: list[str] = Field(
        default_factory=list,
        description="Core technical skills/tools required (normalized, e.g., Python, FastAPI, SQL, React).",
    )
    nice_to_have: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list, description="Cities or countries mentioned.")
    is_remote_friendly: bool = False
    stipend_or_salary: str | None = Field(
        default=None, description="Explicit compensation if mentioned, else null."
    )
    summary: str = Field(
        default="", description="Concise 2-sentence summary of what the candidate will actually build."
    )


class CandidateProfile(BaseModel):
    """Structured profile extracted from an uploaded student/early-career resume PDF."""

    name: str | None = None
    graduation_year: int | None = None
    target_roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    experience_summary: str = ""
    projects: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)


class UserPreferences(BaseModel):
    """Long-term user preferences remembered by the agent across sessions."""

    preferred_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    remote_only: bool = False
    internship_only: bool = True
    must_have_skills: list[str] = Field(default_factory=list)
    excluded_companies: list[str] = Field(default_factory=list)


# --- API Request / Response Models ---


class JobCard(BaseModel):
    id: int
    source: str
    company: str
    title: str
    location: str
    is_remote: bool
    role_level: str
    url: str
    summary: str = ""
    skills: list[str] = Field(default_factory=list)
    match_reasons: list[str] = Field(default_factory=list)
    score: float = 0.0
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    first_seen_at: datetime | None = None
    last_seen_at: datetime | None = None


class JobDetail(JobCard):
    description_text: str
    structured_reqs: dict = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    user_id: str | None = None
    role_level: str | None = None
    location: str | None = None
    remote_only: bool | None = None
    limit: int = Field(default=15, ge=1, le=50)
    mode: Literal["hybrid_rerank", "hybrid", "vector", "bm25"] = "hybrid_rerank"


class SearchResponse(BaseModel):
    query: str
    mode: str
    latency_ms: float
    total_returned: int
    results: list[JobCard]
    degraded: bool = False  # query embedding failed, keyword results only


class InteractionRequest(BaseModel):
    user_id: str
    job_id: int
    action: Literal["save", "dismiss", "view", "apply"]


class ChatRequest(BaseModel):
    user_id: str
    conversation_id: str | None = None
    message: str = Field(..., min_length=1, max_length=4000)
