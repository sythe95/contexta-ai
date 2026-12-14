"""Evaluate explicitly scoped revision comparisons on the development split."""

import argparse
import json
from pathlib import Path
from statistics import median

from app.core.config import get_settings
from app.services.ingestion import IngestionService
from app.services.vector_store import get_vector_store
from app.workflow.graph import QueryWorkflow
from benchmarks.run import load_benchmark, normalize


def run(manifest_path: Path, output: Path, model: str, question_ids: tuple[str, ...] = ()) -> None:
    manifest, manifest_hash, originals = load_benchmark(manifest_path)
    questions = [
        question for question in manifest["questions"]
        if question["split"] == "dev" and question["category"] == "comparison"
        and (not question_ids or question["id"] in question_ids)
    ]
    if not questions:
        raise ValueError("No development comparison questions in this benchmark")
    if set(question_ids) - {question["id"] for question in questions}:
        raise ValueError("Every requested question must be a development comparison")
    settings = get_settings()
    if not settings.openrouter_api_key or model == "openrouter/auto":
        raise ValueError("Configure provider credentials and a fixed model")
    output.mkdir(parents=True)
    settings.llm_model = model
    settings.vector_db_dir = str(output / "chroma")
    settings.upload_dir = str(output / "uploads")
    ingestion = IngestionService()
    store = get_vector_store()
    revisions = {}
    for filename, (_, data) in originals.items():
        _, path = ingestion.ingest_file(filename, data)
        metadata = store.get(where={"stored_path": path}, limit=1, include=["metadatas"])["metadatas"][0]
        revisions[filename] = metadata["revision_id"]

    workflow = QueryWorkflow()
    rows = []
    with (output / "questions.jsonl").open("w", encoding="utf-8") as log:
        for question in questions:
            gold = question["evidence"]
            pair = tuple(dict.fromkeys(revisions[filename] for filename, _, _ in gold))
            if len(pair) != 2:
                raise ValueError(f"{question['id']} must cite exactly two revisions")
            state = workflow.run(question["query"], compare_revision_ids=pair)
            result = state["meta"]["comparison"]
            by_revision = {side.revision_id: side.claims for side in result.sides}
            matches = [
                any(
                    claim.page == page and normalize(quote) in normalize(claim.quote)
                    for claim in by_revision.get(revisions[filename], [])
                )
                for filename, page, quote in gold
            ]
            row = {
                "id": question["id"], "expected": question["expected"], "answer": state["answer"],
                "comparison": result.model_dump(), "complete_gold_quotes": all(matches),
                "gold_quotes_found": sum(matches), "gold_quotes": len(matches),
                "latency_ms": state["meta"]["latency_ms"], "trace": state["meta"]["comparison_trace"],
            }
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(question["id"], result.status, f"{sum(matches)}/{len(matches)} gold quotes", flush=True)
    summary = {
        "manifest_sha256": manifest_hash,
        "model": model,
        "questions": len(rows),
        "complete": sum(row["comparison"]["status"] == "complete" for row in rows),
        "complete_gold_quotes": sum(row["complete_gold_quotes"] for row in rows),
        "gold_quotes_found": sum(row["gold_quotes_found"] for row in rows),
        "gold_quotes": sum(row["gold_quotes"] for row in rows),
        "with_finding": sum(row["comparison"]["finding"] is not None for row in rows),
        "median_latency_ms": median(row["latency_ms"] for row in rows),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/public/reference-v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--question", action="append", default=[])
    args = parser.parse_args()
    run(args.manifest, args.output, args.model, tuple(args.question))
