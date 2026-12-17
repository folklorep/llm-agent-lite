"""Optional, read-only drafts backed by reviewed doc-ingest publications."""
from typing import Callable
import httpx
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=2, max_length=350)


class Evidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    topic: str = Field(pattern=r"^OPS-0[1-6]\.(en|zh)$")
    revision: int = Field(ge=1)
    doc_id: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=256)
    page: int | None = Field(ge=1)
    chunk_index: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    quote: str = Field(min_length=4, max_length=800)


class Recheck(Question):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)
    source: Evidence
    draft: str = Field(min_length=1, max_length=800)


def local_read(topic):
    # Only a route identifier crosses the boundary. No user-provided URLs or redirects.
    return httpx.get("http://127.0.0.1:8010/v1/policies/" + topic, timeout=3,
                     follow_redirects=False, trust_env=False)


def review(reason):
    return {"status": "review", "reason": reason, "source": None, "draft": None}


def routes(classify: Callable, reader: Callable | None, *, scoped=False):
    api = APIRouter(prefix="/v1/grounded", tags=["evidence preview"])

    def resolve(q, request, prior=None):
        routed = classify(q)
        if routed["routing_reason"]:
            return review(routed["routing_reason"])
        topic = routed["hits"][0]["id"] + "." + routed["language"]
        if reader is None:
            return review("reader_disabled")
        try:
            if scoped:
                auth = request.headers.getlist("authorization")
                if len(auth) != 1 or not auth[0].isascii() or not auth[0].startswith("Bearer "):
                    return review("evidence_unavailable")
                response = reader(topic, auth[0])
                if response.headers.get("X-Content-Scope") != "workspace":
                    return review("evidence_unavailable")
            else:
                response = reader(topic)
            if response.status_code != 200:
                return review({404: "unpublished", 410: "withdrawn", 409: "index_changed"}.get(
                    response.status_code, "evidence_unavailable"))
            latest = Evidence.model_validate(response.json())
        except (httpx.HTTPError, OSError, ValueError, ValidationError):
            return review("evidence_unavailable")
        if latest.topic != topic:
            return review("topic_mismatch")
        if prior is not None:
            if prior.source.topic != topic:
                return review("topic_mismatch")
            if prior.source.revision != latest.revision:
                return review("stale_revision")
            if prior.source != latest or prior.draft != latest.quote:
                return review("citation_mismatch")
        return {"status": "verified" if prior else "draft", "source": latest.model_dump(),
                "draft": latest.quote, "reason": "current_excerpt"}

    @api.post("/preview")
    def preview(item: Question, request: Request):
        return resolve(item.question, request)

    @api.post("/check")
    def check(item: Recheck, request: Request):
        return resolve(item.question, request, item)

    return api
