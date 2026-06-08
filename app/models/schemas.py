from typing import Any
from pydantic import BaseModel


class UploadResponse(BaseModel):
    status: str
    filename: str
    chunks_indexed: int


class QueryRequest(BaseModel):
    query: str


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
