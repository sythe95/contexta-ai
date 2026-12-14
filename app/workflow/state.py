from typing import Any, TypedDict

from langchain_core.documents import Document


class QueryState(TypedDict):
    query: str
    contexts: list[Document]
    ranked_contexts: list[Document]
    answer: str
    confidence: float
    retries_used: int
    max_retries: int
    is_retry: bool
    prompt_version: str
    meta: dict[str, Any]
