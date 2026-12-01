import hashlib
import html
import logging
import re
from dataclasses import dataclass

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


@dataclass
class RawJob:
    source: str           # 'greenhouse' | 'lever' | 'ashby'
    source_job_id: str
    company: str
    title: str
    location: str
    is_remote: bool
    role_level: str       # 'internship' | 'new_grad' | 'junior' | 'mid_senior' | 'unknown'
    url: str
    description_text: str
    content_hash: str


# Curated verified public ATS boards (fast, unauthenticated JSON endpoints).
# Mix of Indian startups, global tech companies hiring in India, and remote-friendly AI/dev startups.
GREENHOUSE_BOARDS: list[tuple[str, str]] = [
    ("razorpaysoftwareprivatelimited", "Razorpay"),
    ("stripe", "Stripe"),
    ("figma", "Figma"),
    ("databricks", "Databricks"),
    ("coinbase", "Coinbase"),
    ("airbnb", "Airbnb"),
    ("vercel", "Vercel"),
    ("anthropic", "Anthropic"),
    ("scaleai", "Scale AI"),
    ("gitlab", "GitLab"),
    ("cloudflare", "Cloudflare"),
    ("robinhood", "Robinhood"),
    ("duolingo", "Duolingo"),
    ("discord", "Discord"),
    ("datadog", "Datadog"),
    ("mongodb", "MongoDB"),
    ("twilio", "Twilio"),
]

LEVER_BOARDS: list[tuple[str, str]] = [
    ("cred", "CRED"),
    ("meesho", "Meesho"),
    ("spotify", "Spotify"),
    ("palantir", "Palantir"),
]

ASHBY_BOARDS: list[tuple[str, str]] = [
    ("notion", "Notion"),
    ("linear", "Linear"),
    ("ramp", "Ramp"),
    ("perplexity", "Perplexity"),
    ("elevenlabs", "ElevenLabs"),
    ("modal", "Modal"),
    ("supabase", "Supabase"),
    ("vanta", "Vanta"),
    ("langchain", "LangChain"),
    ("cohere", "Cohere"),
    ("anyscale", "Anyscale"),
    ("pinecone", "Pinecone"),
    ("posthog", "PostHog"),
]

TECH_ROLE_KEYWORDS = (
    "engineer",
    "developer",
    "software",
    "backend",
    "frontend",
    "full stack",
    "fullstack",
    "data",
    "machine learning",
    "ml ",
    "ai ",
    "applied ai",
    "research",
    "intern",
    "sde",
    "swe",
    "product",
    "devops",
    "sre",
    "security",
    "mobile",
    "android",
    "ios",
    "platform",
    "systems",
    "infrastructure",
    "analytics",
    "nlp",
    "llm",
)


def clean_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    soup = BeautifulSoup(unescaped, "html.parser")
    for block in soup.find_all(["p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"]):
        block.insert_before("\n")
        block.insert_after("\n")
    text = soup.get_text()
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned[:12000]


def compute_content_hash(title: str, location: str, description_text: str) -> str:
    payload = f"{title.strip()}|{location.strip()}|{description_text.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_tech_or_intern_role(title: str) -> bool:
    t = title.lower()
    return any(kw in t for kw in TECH_ROLE_KEYWORDS)


def classify_role_level(title: str, description: str = "") -> str:
    t = title.lower()
    if any(k in t for k in ("intern", "internship", "co-op", "coop", "summer 202", "winter 202", "apprentice")):
        return "internship"
    if any(k in t for k in ("new grad", "university grad", "campus", "graduate", "early career", "entry level", "fresher")):
        return "new_grad"
    if any(k in t for k in ("junior", "associate", "sde 1", "sde-1", "sde i", "swe i", "l3", "ic1")):
        return "junior"
    if any(k in t for k in ("senior", "staff", "principal", "lead", "manager", "director", "head of", "vp ", "architect")):
        return "mid_senior"
    # Fallback check in first 600 chars of description
    snippet = description[:600].lower()
    if "internship" in snippet or "currently pursuing" in snippet:
        return "internship"
    if "0-1 year" in snippet or "0-2 year" in snippet or "new graduate" in snippet:
        return "new_grad"
    return "unknown"


def detect_remote(location: str, title: str, is_remote_flag: bool = False) -> bool:
    if is_remote_flag:
        return True
    combined = f"{location} {title}".lower()
    return any(k in combined for k in ("remote", "anywhere", "distributed", "work from home", "wfh"))


async def fetch_greenhouse_board(
    client: httpx.AsyncClient, slug: str, company: str
) -> tuple[list[RawJob], bool]:
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
    try:
        resp = await client.get(url, timeout=20.0)
        if resp.status_code != 200:
            logger.debug("Greenhouse %s returned %s", slug, resp.status_code)
            return [], False
        data = resp.json()
        jobs: list[RawJob] = []
        for item in data.get("jobs", []):
            title = (item.get("title") or "").strip()
            if not title or not is_tech_or_intern_role(title):
                continue
            loc = (item.get("location") or {}).get("name") or "Unknown"
            desc = clean_html(item.get("content") or "")
            if not desc:
                desc = f"{title} at {company} ({loc})"
            job_url = item.get("absolute_url") or ""
            source_job_id = f"{slug}:{item.get('id')}"
            jobs.append(
                RawJob(
                    source="greenhouse",
                    source_job_id=source_job_id,
                    company=company,
                    title=title,
                    location=loc,
                    is_remote=detect_remote(loc, title),
                    role_level=classify_role_level(title, desc),
                    url=job_url,
                    description_text=desc,
                    content_hash=compute_content_hash(title, loc, desc),
                )
            )
        return jobs, True
    except Exception as exc:
        logger.warning("Failed fetching Greenhouse %s: %s", slug, exc)
        return [], False


async def fetch_lever_board(
    client: httpx.AsyncClient, slug: str, company: str
) -> tuple[list[RawJob], bool]:
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    try:
        resp = await client.get(url, timeout=20.0)
        if resp.status_code != 200:
            logger.debug("Lever %s returned %s", slug, resp.status_code)
            return [], False
        data = resp.json()
        if not isinstance(data, list):
            return [], False
        jobs: list[RawJob] = []
        for item in data:
            title = (item.get("text") or "").strip()
            if not title or not is_tech_or_intern_role(title):
                continue
            cats = item.get("categories") or {}
            loc = cats.get("location") or "Unknown"
            workplace = (item.get("workplaceType") or "").lower()
            desc_parts = [item.get("descriptionPlain") or clean_html(item.get("description") or "")]
            for lst in item.get("lists") or []:
                header = lst.get("text") or ""
                body = clean_html(lst.get("content") or "")
                if header or body:
                    desc_parts.append(f"{header}\n{body}")
            if item.get("additionalPlain"):
                desc_parts.append(item["additionalPlain"])
            desc = "\n\n".join(p.strip() for p in desc_parts if p and p.strip())[:12000]
            if not desc:
                desc = f"{title} at {company} ({loc})"
            job_url = item.get("hostedUrl") or item.get("applyUrl") or ""
            source_job_id = f"{slug}:{item.get('id')}"
            jobs.append(
                RawJob(
                    source="lever",
                    source_job_id=source_job_id,
                    company=company,
                    title=title,
                    location=loc,
                    is_remote=detect_remote(loc, title, workplace == "remote"),
                    role_level=classify_role_level(title, desc),
                    url=job_url,
                    description_text=desc,
                    content_hash=compute_content_hash(title, loc, desc),
                )
            )
        return jobs, True
    except Exception as exc:
        logger.warning("Failed fetching Lever %s: %s", slug, exc)
        return [], False


async def fetch_ashby_board(
    client: httpx.AsyncClient, slug: str, company: str
) -> tuple[list[RawJob], bool]:
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    try:
        resp = await client.get(url, timeout=20.0)
        if resp.status_code != 200:
            logger.debug("Ashby %s returned %s", slug, resp.status_code)
            return [], False
        data = resp.json()
        jobs: list[RawJob] = []
        for item in data.get("jobs", []):
            title = (item.get("title") or "").strip()
            if not title or not is_tech_or_intern_role(title):
                continue
            loc = item.get("location") or "Unknown"
            is_remote_flag = bool(item.get("isRemote"))
            desc = item.get("descriptionPlain") or clean_html(item.get("descriptionHtml") or "")
            desc = desc[:12000] if desc else f"{title} at {company} ({loc})"
            job_url = item.get("jobUrl") or item.get("applyUrl") or ""
            source_job_id = f"{slug}:{item.get('id')}"
            jobs.append(
                RawJob(
                    source="ashby",
                    source_job_id=source_job_id,
                    company=company,
                    title=title,
                    location=loc,
                    is_remote=detect_remote(loc, title, is_remote_flag),
                    role_level=classify_role_level(title, desc),
                    url=job_url,
                    description_text=desc,
                    content_hash=compute_content_hash(title, loc, desc),
                )
            )
        return jobs, True
    except Exception as exc:
        logger.warning("Failed fetching Ashby %s: %s", slug, exc)
        return [], False
