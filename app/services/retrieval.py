from functools import lru_cache
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

from app.core.config import get_settings

@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    local_path = get_settings().reranker_model_path
    if local_path.startswith("./") or local_path.startswith("../"):
        from pathlib import Path
        local_path = str((Path(__file__).resolve().parents[2] / local_path).resolve())
    
    from pathlib import Path
    p = Path(local_path)
    if not p.exists() and (local_path.startswith("/models") or local_path.startswith("\\models")):
        local_path = "cross-encoder/ms-marco-MiniLM-L6-v2"

    try:
        return CrossEncoder(local_path, max_length=512, local_files_only=True)
    except Exception:
        return CrossEncoder(local_path, max_length=512)

def rerank_documents(query: str, documents: list[Document], top_k: int) -> list[Document]:
    if not documents:
        return []
    
    reranker = get_reranker()
    
    # Create pairs of (Query, Document Content) for the CrossEncoder to evaluate
    pairs = [[query, doc.page_content] for doc in documents]
    
    # Predict relevance scores
    scores = reranker.predict(pairs)
    
    # Combine scores with documents and sort descending
    scored_docs = list(zip(scores, documents))
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # Return the highly-filtered top_k
    return [doc for score, doc in scored_docs[:top_k]]


def reciprocal_rank_fusion(
    dense: list[Document], lexical: list[Document], top_k: int, rank_constant: int = 10,
) -> list[Document]:
    passages = {}
    scores = {}
    for ranking in (dense, lexical):
        seen = set()
        for rank, doc in enumerate(ranking, 1):
            key = doc.id or doc.metadata.get("passage_id") or (
                doc.metadata.get("stored_path"), doc.metadata.get("chunk_id"), doc.page_content,
            )
            if key in seen:
                continue
            seen.add(key)
            passages.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank_constant + rank)
    return [passages[key] for key in sorted(scores, key=scores.get, reverse=True)[:top_k]]
