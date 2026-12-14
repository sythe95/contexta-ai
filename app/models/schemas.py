from typing import Any, Literal
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    status: str
    filename: str
    chunks_indexed: int


class QueryRequest(BaseModel):
    query: str
    document_id: str | None = None
    revision_id: str | None = None
    compare_revision_ids: tuple[str, str] | None = None


class RevisionChoice(BaseModel):
    revision_id: str
    source: str


class PassageClaim(BaseModel):
    passage_id: str
    page: int
    quote: str


class ComparisonSide(RevisionChoice):
    claims: list[PassageClaim] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)


class ComparisonFinding(BaseModel):
    kind: Literal["changed", "unchanged"]
    values: tuple[str, str]
    passage_ids: tuple[str, str]


class RevisionComparison(BaseModel):
    status: Literal["complete", "partial", "insufficient_evidence", "clarification_required"]
    sides: list[ComparisonSide] = Field(default_factory=list)
    choices: list[RevisionChoice] = Field(default_factory=list)
    finding: ComparisonFinding | None = None
    verification_error: Literal["output_limit"] | None = None


class SourceChunk(BaseModel):
    content: str
    source: str
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    source_context: list[SourceChunk]
    retries_used: int
    latency_ms: int
    prompt_version: str
    generation_status: Literal["ok", "generation_failed"] | None = None
    comparison: RevisionComparison | None = None
