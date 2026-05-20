from functools import lru_cache

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import QueryRequest, QueryResponse, SourceChunk, UploadResponse
from app.services.ingestion import IngestionService
from app.services.tracker import TrackingService
from app.workflow.graph import QueryWorkflow

router = APIRouter()


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    return IngestionService()


@lru_cache(maxsize=1)
def get_workflow() -> QueryWorkflow:
    return QueryWorkflow()


@lru_cache(maxsize=1)
def get_tracker() -> TrackingService:
    return TrackingService()


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        chunk_count = get_ingestion_service().ingest_file(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadResponse(status="ok", filename=file.filename, chunks_indexed=chunk_count)


@router.post("/query", response_model=QueryResponse)
async def query_documents(payload: QueryRequest) -> QueryResponse:
    result = get_workflow().run(payload.query)

    contexts = [
        SourceChunk(
            content=doc.page_content,
            source=doc.metadata.get("source", "unknown"),
            metadata=doc.metadata,
        )
        for doc in result["contexts"]
    ]

    latency_ms = int(result["meta"].get("latency_ms", 0))

    get_tracker().log_query(
        query=payload.query,
        answer=result["answer"],
        score=result["confidence"],
        latency_ms=latency_ms,
        prompt_version=result["prompt_version"],
        retries_used=result["retries_used"],
    )

    return QueryResponse(
        answer=result["answer"],
        confidence=result["confidence"],
        source_context=contexts,
        retries_used=result["retries_used"],
        latency_ms=latency_ms,
        prompt_version=result["prompt_version"],
    )
