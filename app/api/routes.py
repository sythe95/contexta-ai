from functools import lru_cache
import json
import logging
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.models.schemas import QueryRequest, QueryResponse, SourceChunk, UploadResponse
from app.services.ingestion import IngestionService, UPLOAD_LOCK, load_extracted_pages, page_index_path
from app.services.model_connections import ModelConnection, get_active_connection
from app.services.tracker import TrackingService
from app.workflow.graph import QueryWorkflow

router = APIRouter()
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    return IngestionService()


@lru_cache(maxsize=1)
def get_workflow(connection: ModelConnection | None = None) -> QueryWorkflow:
    return QueryWorkflow(connection)


@lru_cache(maxsize=1)
def get_tracker() -> TrackingService:
    return TrackingService()


def pregenerate_and_cache_summary_sync(stored_path: str):
    from pathlib import Path
    from app.services.vector_store import get_chunks_by_ids, get_chunks_by_metadata
    
    summary_file = Path(stored_path).with_suffix(Path(stored_path).suffix + ".summary")
    if summary_file.exists():
        return
        
    chunks = get_chunks_by_ids(stored_path, [0, 1, 2])
    if not chunks:
        chunks = get_chunks_by_metadata({"stored_path": stored_path})[:3]
        
    if not chunks:
        return
        
    content_to_summarize = "\n\n".join(d.page_content for d in chunks)[:6000]
    
    summary_prompt = (
        "You are an expert document summarizer.\n"
        "Provide a concise, high-level executive summary (3-4 sentences) of the following document based on its initial sections.\n"
        "Highlight the main purpose and key topics discussed.\n\n"
        f"Document Content:\n{content_to_summarize}\n\n"
        "Executive Summary:"
    )
    
    try:
        workflow = get_workflow(get_active_connection())
        response = workflow.rag.llm.invoke(summary_prompt)
        summary_text = response.content.strip()
        summary_file.write_text(summary_text, encoding="utf-8")
    except Exception as exc:
        LOGGER.warning("Summary pre-generation failed (%s)", type(exc).__name__)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...), document_id: str | None = Form(default=None),
) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        chunk_count, stored_path = get_ingestion_service().ingest_file(file.filename, content, document_id)
        # Pregenerate and cache summary inline
        pregenerate_and_cache_summary_sync(stored_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadResponse(status="ok", filename=file.filename, chunks_indexed=chunk_count)


@router.post("/query", response_model=QueryResponse)
async def query_documents(payload: QueryRequest) -> QueryResponse:
    if payload.compare_revision_ids and payload.revision_id:
        raise HTTPException(status_code=422, detail="Select a revision pair or a single revision")
    result = get_workflow(get_active_connection()).run(
        payload.query, document_id=payload.document_id, revision_id=payload.revision_id,
        compare_revision_ids=payload.compare_revision_ids,
    )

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
        comparison_trace=result["meta"].get("comparison_trace"),
    )

    return QueryResponse(
        answer=result["answer"],
        confidence=result["confidence"],
        source_context=contexts,
        retries_used=result["retries_used"],
        latency_ms=latency_ms,
        prompt_version=result["prompt_version"],
        generation_status=result["meta"].get("generation_status"),
        comparison=result["meta"].get("comparison"),
    )


@router.get("/api/files")
async def list_files():
    from app.services.vector_store import get_all_documents
    import os
    from pathlib import Path
    from datetime import datetime, timezone
    
    docs = get_all_documents(limit=10000)
    files_dict = {}
    
    for doc in docs:
        stored_path = doc.metadata.get("stored_path")
        if not stored_path:
            continue
        
        if stored_path not in files_dict:
            filename = doc.metadata.get("source", os.path.basename(stored_path))
            
            size_bytes = 0
            updated_at = ""
            if os.path.exists(stored_path):
                stat = os.stat(stored_path)
                size_bytes = stat.st_size
                updated_at = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
            
            summary = ""
            summary_file = Path(stored_path).with_suffix(Path(stored_path).suffix + ".summary")
            if summary_file.exists():
                try:
                    summary = summary_file.read_text(encoding="utf-8")
                except Exception:
                    pass
            
            files_dict[stored_path] = {
                "filename": filename,
                "stored_path": stored_path,
                "size_bytes": size_bytes,
                "updated_at": updated_at,
                "num_chunks": 0,
                "status": "Clean",
                "summary": summary,
                "document_id": doc.metadata.get("document_id"),
                "revision_id": doc.metadata.get("revision_id"),
                "content_sha256": doc.metadata.get("content_sha256"),
            }
        
        files_dict[stored_path]["num_chunks"] += 1
        
    return list(files_dict.values())


@router.delete("/api/files")
async def delete_file(stored_path: str):
    from app.core.config import get_settings
    from app.services.lexical_index import delete_documents
    from app.services.vector_store import get_vector_store
    original = Path(stored_path)
    if not original.resolve().is_relative_to(Path(get_settings().upload_dir).resolve()):
        raise HTTPException(status_code=404, detail="File not found in upload directory")
    with UPLOAD_LOCK:
        store = get_vector_store()
        existing = store.get(where={"stored_path": stored_path}, limit=1, include=[])
        if not existing["ids"]:
            raise HTTPException(status_code=404, detail="File not found in index")
        delete_documents(store, {"stored_path": stored_path})
        original.unlink(missing_ok=True)
        page_index_path(original).unlink(missing_ok=True)
        original.with_suffix(original.suffix + ".summary").unlink(missing_ok=True)
    return {"status": "ok"}


@router.get("/api/files/preview")
async def preview_file(stored_path: str | None = None, passage_id: str | None = None):
    from app.services.vector_store import get_chunks_by_metadata
    if passage_id:
        passages = get_chunks_by_metadata({"passage_id": passage_id})
        if not passages or (stored_path and passages[0].metadata["stored_path"] != stored_path):
            raise HTTPException(status_code=404, detail="Passage not found")
        metadata = passages[0].metadata
        original = Path(metadata["stored_path"])
        try:
            pages = load_extracted_pages(metadata["stored_path"])
            content = pages[str(metadata["page"])]
        except (OSError, KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="Extracted page unavailable") from exc
        return {
            "stored_path": str(original),
            "content": content,
            "passage": metadata,
            "highlight": content[metadata["start_offset"]:metadata["end_offset"]],
        }

    if not stored_path:
        raise HTTPException(status_code=422, detail="A stored path or passage ID is required")
    chunks = get_chunks_by_metadata({"stored_path": stored_path})
    if not chunks:
        # Existing chat citations can still use the pre-migration stored path.
        from app.core.config import get_settings

        index_dir = Path(get_settings().vector_db_dir).resolve()
        try:
            migration = json.loads((index_dir.parent / "report.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            migration = {}
        if migration.get("ready") and Path(migration.get("vector_db_dir", "")).resolve() == index_dir:
            staged = next((item["staged"] for item in migration["files"] if item["original"] == stored_path), None)
            if staged:
                chunks = get_chunks_by_metadata({"stored_path": staged})
    if not chunks:
        raise HTTPException(status_code=404, detail="File not found in index")
        
    chunks.sort(key=lambda d: d.metadata.get("chunk_id", 0))
    full_text = "\n\n".join(d.page_content for d in chunks)
    
    sections = []
    for d in chunks:
        h1 = d.metadata.get("Header_1")
        h2 = d.metadata.get("Header_2")
        h3 = d.metadata.get("Header_3")
        page = d.metadata.get("page", 1)
        sections.append({
            "Header_1": h1,
            "Header_2": h2,
            "Header_3": h3,
            "page": page,
            "chunk_id": d.metadata.get("chunk_id", 0),
            "passage_id": d.metadata.get("passage_id"),
        })
        
    return {
        "stored_path": stored_path,
        "content": full_text,
        "sections": sections
    }


@router.get("/api/files/summary")
async def get_file_summary(stored_path: str):
    from pathlib import Path
    summary_file = Path(stored_path).with_suffix(Path(stored_path).suffix + ".summary")
    if summary_file.exists():
        try:
            return {"stored_path": stored_path, "summary": summary_file.read_text(encoding="utf-8")}
        except Exception:
            pass
            
    # Fallback to dynamic summary if not cached
    from app.services.vector_store import get_chunks_by_ids, get_chunks_by_metadata
    
    chunks = get_chunks_by_ids(stored_path, [0, 1, 2])
    if not chunks:
        chunks = get_chunks_by_metadata({"stored_path": stored_path})[:3]
        
    if not chunks:
        raise HTTPException(status_code=404, detail="No content found for this file")
        
    content_to_summarize = "\n\n".join(d.page_content for d in chunks)[:6000]
    
    summary_prompt = (
        "You are an expert document summarizer.\n"
        "Provide a concise, high-level executive summary (3-4 sentences) of the following document based on its initial sections.\n"
        "Highlight the main purpose and key topics discussed.\n\n"
        f"Document Content:\n{content_to_summarize}\n\n"
        "Executive Summary:"
    )
    
    try:
        workflow = get_workflow(get_active_connection())
        response = workflow.rag.llm.invoke(summary_prompt)
        summary_text = response.content.strip()
        # Save to cache
        summary_file.write_text(summary_text, encoding="utf-8")
    except Exception as exc:
        LOGGER.warning("Summary generation failed (%s)", type(exc).__name__)
        summary_text = "Could not generate a summary with the active model."
        
    return {"stored_path": stored_path, "summary": summary_text}


@router.get("/api/logs")
async def get_logs_endpoint(limit: int = 50):
    logs = get_tracker().get_logs(limit=limit)
    return logs


@router.delete("/api/logs")
async def clear_logs_endpoint():
    get_tracker().clear_logs()
    return {"status": "ok"}


@router.get("/api/stats")
async def get_stats_endpoint():
    from app.services.vector_store import get_all_documents
    import sqlite3
    
    docs = get_all_documents(limit=10000)
    stored_paths = set()
    for d in docs:
        sp = d.metadata.get("stored_path")
        if sp:
            stored_paths.add(sp)
            
    total_files = len(stored_paths)
    total_chunks = len(docs)
    
    tracker = get_tracker()
    total_queries = 0
    avg_latency = 0.0
    avg_confidence = 0.0
    
    try:
        with sqlite3.connect(tracker.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """
                SELECT 
                    COUNT(*) as count,
                    AVG(latency_ms) as avg_latency,
                    AVG(score) as avg_score
                FROM query_logs
                """
            ).fetchone()
            
            if row and row["count"] > 0:
                total_queries = row["count"]
                avg_latency = round(row["avg_latency"] or 0, 1)
                avg_confidence = round(row["avg_score"] or 0.0, 3)
    except Exception:
        pass
        
    return {
        "total_files": total_files,
        "total_chunks": total_chunks,
        "total_queries": total_queries,
        "avg_latency_ms": avg_latency,
        "avg_confidence": avg_confidence
    }

