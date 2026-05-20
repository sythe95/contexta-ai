from functools import lru_cache # <-- New import

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import get_settings

@lru_cache(maxsize=1) # <-- CRITICAL: Caches the model in RAM
def get_embeddings() -> HuggingFaceEmbeddings:
    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"local_files_only": True}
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
