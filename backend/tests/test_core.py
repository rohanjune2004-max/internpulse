import pytest
from pydantic import ValidationError

from app.ingestion.sources import (
    classify_role_level,
    clean_html,
    compute_content_hash,
    detect_remote,
)
from app.models import CandidateProfile, StructuredJobRequirements
from app.search.engine import _cosine_sim


def test_content_hash_is_deterministic_and_sensitive():
    h1 = compute_content_hash("Backend Intern", "Bengaluru", "Build FastAPI services")
    h2 = compute_content_hash("Backend Intern", "Bengaluru", "Build FastAPI services")
    h3 = compute_content_hash("Backend Intern", "Remote", "Build FastAPI services")
    assert h1 == h2
    assert h1 != h3


def test_clean_html_strips_tags_and_entities():
    raw = "<div><p>Build <b>LLM</b> &amp; Python APIs</p><br/><ul><li>FastAPI</li></ul></div>"
    cleaned = clean_html(raw)
    assert "Build LLM & Python APIs" in cleaned
    assert "FastAPI" in cleaned
    assert "<div>" not in cleaned


def test_classify_role_level():
    assert classify_role_level("Software Engineering Intern - Summer 2026") == "internship"
    assert classify_role_level("New Grad Backend Engineer") == "new_grad"
    assert classify_role_level("Junior ML Engineer") == "junior"
    assert classify_role_level("Staff Infrastructure Engineer") == "mid_senior"


def test_detect_remote():
    assert detect_remote("Remote - India", "Backend Intern") is True
    assert detect_remote("Bengaluru, India", "Software Engineer (WFH)") is True
    assert detect_remote("Bengaluru, India", "Software Engineer") is False


def test_pydantic_structured_schemas():
    req = StructuredJobRequirements(
        role_level="internship",
        skills=["Python", "FastAPI", "SQL"],
        is_remote_friendly=True,
        summary="Build backend APIs and LLM agents.",
    )
    assert req.role_level == "internship"

    with pytest.raises(ValidationError):
        StructuredJobRequirements(role_level="ceo_invalid")  # type: ignore[arg-type]

    profile = CandidateProfile(
        name="Rohan",
        graduation_year=2027,
        skills=["Python", "SQL"],
    )
    assert profile.graduation_year == 2027


def test_cosine_similarity():
    assert _cosine_sim([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert _cosine_sim([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert _cosine_sim([0.0, 0.0], [1.0, 0.0]) == 0.0
