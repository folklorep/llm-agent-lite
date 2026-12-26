"""Optional, read-only drafts backed by reviewed doc-ingest publications."""
from decimal import Decimal
from typing import Callable, Literal
import httpx
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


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


METRIC_TOPIC = r"^MET-0[1-6]\.(en|zh)$"
UNITS = {"p95_latency": {"ms", "s"}, "success_rate": {"%"}, "requests": {"count"}}


class MetricEvidence(Evidence):
    topic: str = Field(pattern=METRIC_TOPIC)


class MetricClaim(BaseModel):
    """A single explicit claim, never inferred from arbitrary question text."""
    model_config = ConfigDict(strict=True, extra="forbid")
    topic: str = Field(pattern=METRIC_TOPIC)
    revision: int = Field(ge=1, le=10**9)
    month: str = Field(pattern=r"^[1-9][0-9]{3}-(0[1-9]|1[0-2])$")
    metric: Literal["p95_latency", "success_rate", "requests"]
    value: str = Field(pattern=r"^(0|[1-9][0-9]{0,11})(\.[0-9]{1,6})?$")
    unit: Literal["ms", "s", "%", "count"]

    @model_validator(mode="after")
    def valid_measurement(self):
        if self.unit not in UNITS[self.metric]:
            raise ValueError("unit does not match metric")
        if self.unit == "%" and Decimal(self.value) > 100:
            raise ValueError("invalid percentage")
        if self.unit == "count" and "." in self.value:
            raise ValueError("integer count required")
        return self


def verify_metric(claim: MetricClaim, latest: MetricEvidence):
    """A reviewed excerpt contains complete records separated by semicolons."""
    if latest.revision != claim.revision:
        return review("stale_revision")
    matches = []
    for row in latest.quote.split(";"):
        try:
            topic, month, metric, measurement = (part.strip() for part in row.split("|"))
            value, unit = measurement.split()
            fact = MetricClaim(topic=topic, revision=latest.revision, month=month,
                               metric=metric, value=value, unit=unit)
        except ValueError:
            return review("invalid_metric_source")
        if topic != latest.topic:
            return review("topic_mismatch")
        if month == claim.month and metric == claim.metric:
            matches.append((fact, row.strip()))
    if not matches:
        return review("metric_missing")
    if len(matches) != 1:
        return review("ambiguous_metric")
    fact, line = matches[0]
    if fact.unit != claim.unit:
        return review("unit_mismatch")
    if Decimal(fact.value) != Decimal(claim.value):
        return review("value_mismatch")
    return {"status": "verified", "reason": "metric_match", "draft": None,
            "source": dict(latest.model_dump(exclude={"quote"}), quote=line)}


def routes(classify: Callable, reader: Callable | None, *, scoped=False):
    api = APIRouter(prefix="/v1/grounded", tags=["evidence preview"])

    def current(topic, request, schema):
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
            latest = schema.model_validate(response.json())
        except (httpx.HTTPError, OSError, ValueError, ValidationError):
            return review("evidence_unavailable")
        if latest.topic != topic:
            return review("topic_mismatch")
        return latest

    @api.post("/verify-metric")
    def check_metric(item: MetricClaim, request: Request):
        result = current(item.topic, request, MetricEvidence)
        if isinstance(result, MetricEvidence):
            return verify_metric(item, result)
        return result

    def resolve(q, request, prior=None):
        routed = classify(q)
        if routed["routing_reason"]:
            return review(routed["routing_reason"])
        topic = routed["hits"][0]["id"] + "." + routed["language"]
        latest = current(topic, request, Evidence)
        if not isinstance(latest, Evidence):
            return latest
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
