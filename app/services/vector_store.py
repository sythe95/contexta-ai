from functools import lru_cache # <-- New import

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import get_settings

@lru_cache(maxsize=1) # <-- CRITICAL: Caches the model in RAM
def get_embeddings() -> HuggingFaceEmbeddings:
    settings = get_settings()
    model_path = settings.embedding_model
    if model_path.startswith("./") or model_path.startswith("../"):
        from pathlib import Path
        model_path = str((Path(__file__).resolve().parents[2] / model_path).resolve())
    try:
        return HuggingFaceEmbeddings(
            model_name=model_path,
            model_kwargs={"local_files_only": True}
        )
    except Exception:
        return HuggingFaceEmbeddings(
            model_name=model_path,
            model_kwargs={"local_files_only": False}
        )

@lru_cache(maxsize=1) # <-- CRITICAL: Caches the DB connection
def get_vector_store() -> Chroma:
    settings = get_settings()
    return Chroma(
        collection_name="rag_documents",
        embedding_function=get_embeddings(),
        persist_directory=settings.vector_db_dir,
    )

def get_all_documents(limit: int = 5000) -> list[Document]:
    store = get_vector_store()
    rows = store._collection.get(limit=limit, include=["documents", "metadatas"])  # noqa: SLF001
    docs = rows.get("documents", []) or []
    metas = rows.get("metadatas", []) or []

    result: list[Document] = []
    for i, text in enumerate(docs):
        metadata = metas[i] if i < len(metas) and metas[i] is not None else {}
        result.append(Document(page_content=text, metadata=metadata))
    return result

def get_chunks_by_ids(stored_path: str, chunk_ids: list[int]) -> list[Document]:
    store = get_vector_store()
    # Query ChromaDB for specific chunks belonging to the exact same document
    results = store._collection.get(
        where={
            "$and": [
                {"stored_path": stored_path},
                {"chunk_id": {"$in": chunk_ids}}
            ]
        },
        include=["documents", "metadatas"]
    )
    
    docs = []
    for i, text in enumerate(results.get("documents", [])):
        metas = results.get("metadatas", [])
        metadata = metas[i] if i < len(metas) and metas[i] is not None else {}
        docs.append(Document(page_content=text, metadata=metadata))
    return docs


def get_all_document_outlines() -> dict[str, dict]:
    store = get_vector_store()
    # Get all chunk metadatas (limit=10000 for extraction)
    rows = store._collection.get(limit=10000, include=["metadatas"])
    metas = rows.get("metadatas", []) or []
    
    outlines = {}
    for meta in metas:
        if not meta or "stored_path" not in meta:
            continue
        
        path = meta["stored_path"]
        source = meta.get("source", "unknown")
        h1 = meta.get("Header_1")
        h2 = meta.get("Header_2")
        h3 = meta.get("Header_3")
        page = meta.get("page", 1)
        
        if path not in outlines:
            outlines[path] = {
                "source": source,
                "sections": set()
            }
            
        if h1 or h2 or h3:
            outlines[path]["sections"].add((h1, h2, h3, page))
            
    result = {}
    for path, data in outlines.items():
        sorted_sections = sorted(list(data["sections"]), key=lambda x: (x[3] if x[3] is not None else 9999, x[0] or "", x[1] or ""))
        formatted_sections = []
        for h1, h2, h3, page in sorted_sections:
            formatted_sections.append({
                "Header_1": h1,
                "Header_2": h2,
                "Header_3": h3,
                "page": page
            })
        result[path] = {
            "source": data["source"],
            "sections": formatted_sections
        }
        
    return result


def get_chunks_by_metadata(where_clause: dict) -> list[Document]:
    store = get_vector_store()
    results = store._collection.get(
        where=where_clause,
        include=["documents", "metadatas"]
    )
    
    docs = []
    for i, text in enumerate(results.get("documents", [])):
        metas = results.get("metadatas", [])
        metadata = metas[i] if i < len(metas) and metas[i] is not None else {}
        docs.append(Document(page_content=text, metadata=metadata))
    return docs
