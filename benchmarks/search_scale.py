"""Measure warm lexical lookup on a controlled, growing Chroma corpus."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import get_settings
from app.services.lexical_index import index_documents, lexical_search
from app.services.rag import RAGService
from app.services.retrieval import rerank_documents


class FixtureEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def timed(operation, samples: int) -> float:
    durations = []
    for _ in range(samples):
        started = perf_counter()
        operation()
        durations.append((perf_counter() - started) * 1000)
    return median(durations)


def run(output: Path) -> Path:
    output.mkdir(parents=True)
    get_settings().vector_db_dir = str(output / "chroma")
    store = Chroma(
        collection_name="rag_documents", persist_directory=get_settings().vector_db_dir,
        embedding_function=FixtureEmbeddings(),
    )

    def capped_lookup(code):
        rows = store.get(limit=10000, include=["documents", "metadatas"])
        return [key for key, text in zip(rows["ids"], rows["documents"]) if code in text]

    def indexed_lookup(code):
        return [doc.id for doc in lexical_search(store, code, 25, {})]

    code = "RLY-047-BASE"
    late_code = "RLY-047-LATE"
    count = 0
    results = []
    for size in (1000, 10000, 12500):
        for start in range(count, size, 1000):
            batch = [
                Document(
                    page_content=f"Maintenance notes for circuit {index}. "
                    + (code if index == 0 else late_code if index == 12000 else "Routine inspection."),
                    metadata={"document_id": "fixture", "revision_id": "fixture"},
                )
                for index in range(start, min(start + 1000, size))
            ]
            index_documents(store, batch, [f"passage-{index}" for index in range(start, start + len(batch))])
        count = size
        assert capped_lookup(code) == indexed_lookup(code) == ["passage-0"]
        measurement = {
            "chunks": size,
            "capped_fetch_and_exact_match_median_ms": timed(lambda: capped_lookup(code), 9),
            "indexed_bm25_median_ms": timed(lambda: indexed_lookup(code), 9),
        }
        results.append(measurement)
        print(measurement, flush=True)

    capped = capped_lookup(late_code)
    indexed = indexed_lookup(late_code)
    assert not capped and indexed == ["passage-12000"]
    with (
        patch("app.services.rag.get_vector_store", return_value=store),
        patch.object(RAGService, "_build_llm", return_value=None),
    ):
        fused = RAGService().retrieve(late_code, document_id="fixture", revision_id="fixture")
    reranked = rerank_documents(late_code, fused, top_k=5)
    late_rank = next((rank for rank, doc in enumerate(reranked, 1) if doc.id == indexed[0]), None)
    assert late_rank is not None
    target = output / "summary.json"
    target.write_text(json.dumps({
        "samples_per_size": 9, "measurements": results,
        "late_identifier": late_code, "position": 12001,
        "capped_hits": capped, "indexed_hits": indexed,
        "late_identifier_rank_in_reranked_top_five": late_rank,
        "capped_baseline": "Chroma fetch of at most 10,000 chunks and literal containment; excludes old ranking cost",
    }, indent=2), encoding="utf-8")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.output))
