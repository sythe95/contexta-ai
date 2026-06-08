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
    
    workflow = get_workflow()
    summary_prompt = (
        "You are an expert document summarizer.\n"
        "Provide a concise, high-level executive summary (3-4 sentences) of the following document based on its initial sections.\n"
        "Highlight the main purpose and key topics discussed.\n\n"
        f"Document Content:\n{content_to_summarize}\n\n"
        "Executive Summary:"
    )
    
    try:
        response = workflow.rag.llm.invoke(summary_prompt)
        summary_text = response.content.strip()
        summary_file.write_text(summary_text, encoding="utf-8")
    except Exception as e:
        print(f"Failed to pregenerate summary: {str(e)}")


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        chunk_count, stored_path = get_ingestion_service().ingest_file(file.filename, content)
        # Pregenerate and cache summary inline
        pregenerate_and_cache_summary_sync(stored_path)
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
                "summary": summary
            }
        
        files_dict[stored_path]["num_chunks"] += 1
        
    return list(files_dict.values())


@router.delete("/api/files")
async def delete_file(stored_path: str):
    from app.services.vector_store import get_vector_store
    from pathlib import Path
    import os
    
    store = get_vector_store()
    try:
        store._collection.delete(where={"stored_path": stored_path})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chroma delete failed: {str(e)}")
        
    if os.path.exists(stored_path):
        try:
            os.remove(stored_path)
        except Exception:
            pass
            
    summary_file = Path(stored_path).with_suffix(Path(stored_path).suffix + ".summary")
    if summary_file.exists():
        try:
            os.remove(summary_file)
        except Exception:
            pass
            
    return {"status": "ok"}


@router.get("/api/files/preview")
async def preview_file(stored_path: str):
    from app.services.vector_store import get_chunks_by_metadata
    
    chunks = get_chunks_by_metadata({"stored_path": stored_path})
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
            "chunk_id": d.metadata.get("chunk_id", 0)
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
    
    workflow = get_workflow()
    summary_prompt = (
        "You are an expert document summarizer.\n"
        "Provide a concise, high-level executive summary (3-4 sentences) of the following document based on its initial sections.\n"
        "Highlight the main purpose and key topics discussed.\n\n"
        f"Document Content:\n{content_to_summarize}\n\n"
        "Executive Summary:"
    )
    
    try:
        response = workflow.rag.llm.invoke(summary_prompt)
        summary_text = response.content.strip()
        # Save to cache
        summary_file.write_text(summary_text, encoding="utf-8")
    except Exception as e:
        summary_text = f"Could not generate summary: {str(e)}"
        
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

