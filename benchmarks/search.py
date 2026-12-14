"""Replay the development split through retrieval only, with local models."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from app.core.config import get_settings
from app.services.ingestion import IngestionService
from app.services.rag import RAGService
from app.services.vector_store import get_vector_store
from app.workflow.graph import QueryWorkflow
from benchmarks.run import evidence_matches, load_benchmark, ranked_sources


def run(manifest_path: Path, output: Path) -> Path:
    manifest, digest, corpus = load_benchmark(manifest_path)
    questions = [item for item in manifest["questions"] if item["split"] == "dev"]
    output.mkdir(parents=True)
    settings = get_settings()
    settings.vector_db_dir = str(output / "chroma")
    settings.upload_dir = str(output / "uploads")
    ingestion = IngestionService()
    for filename, (_, raw) in corpus.items():
        ingestion.ingest_file(filename, raw)
    store = get_vector_store()

    results = defaultdict(list)
    with (
        patch.object(RAGService, "_build_llm", return_value=None),
        (output / "questions.jsonl").open("w", encoding="utf-8") as log,
    ):
        workflow = QueryWorkflow()
        k = workflow.rag.top_k
        for question in questions:
            query = question["query"]
            started = perf_counter()
            dense = store.similarity_search(query, k=max(k * 4, 12))[:k]
            dense_seconds = perf_counter() - started
            started = perf_counter()
            hybrid = workflow.rag.retrieve(query)
            hybrid_seconds = perf_counter() - started
            intent = "comparison" if question["category"] == "comparison" else "definition"
            started = perf_counter()
            reranked = workflow._rerank({
                "query": query, "contexts": hybrid, "meta": {"intent": intent},
            })["contexts"]
            reranked_seconds = hybrid_seconds + perf_counter() - started
            for mode, candidates, seconds in (
                ("dense", dense, dense_seconds),
                ("hybrid", hybrid, hybrid_seconds),
                ("hybrid_with_reranking_and_expansion", reranked, reranked_seconds),
            ):
                evidence = evidence_matches(question, ranked_sources(candidates), 5)
                row = {
                    "id": question["id"], "category": question["category"], "mode": mode,
                    "complete_evidence": all(item["ranks"] for item in evidence) if evidence else None,
                    "latency_ms": seconds * 1000,
                }
                results[mode].append(row)
                log.write(json.dumps(row) + "\n")
            log.flush()
            print(question["id"], flush=True)

    summary = {}
    for mode, rows in results.items():
        answerable = [row for row in rows if row["complete_evidence"] is not None]
        comparisons = [row for row in rows if row["category"] == "comparison"]
        summary[mode] = {
            "questions": len(rows),
            "answerable": len(answerable),
            "complete_evidence": sum(row["complete_evidence"] for row in answerable),
            "comparisons": len(comparisons),
            "both_sides": sum(row["complete_evidence"] for row in comparisons),
            "median_latency_ms": median(row["latency_ms"] for row in rows),
        }
    result = output / "summary.json"
    result.write_text(json.dumps({"manifest_sha256": digest, "cutoff": 5, "modes": summary}, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/public/reference-v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.manifest, args.output))
