"""Run from the repository root with python -m benchmarks.run."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    return " ".join(text.split())


def load_benchmark(path):
    manifest_bytes = path.read_bytes()
    manifest = json.loads(manifest_bytes)
    documents = {}
    revisions = set()
    for doc in manifest["documents"]:
        file = doc["file"]
        revision = (doc["family"], doc["revision"])
        if Path(file).name != file or file in documents or revision in revisions:
            raise ValueError(f"Invalid or duplicate document: {file}")
        data = (path.parent / "corpus" / file).read_bytes()
        if doc.get("sha256", sha256(data)) != sha256(data):
            raise ValueError(f"Document hash mismatch: {file}")
        documents[file] = (doc, data)
        revisions.add(revision)

    ids = set()
    family_splits = {}
    for question in manifest["questions"]:
        key, split, family = (question[field] for field in ("id", "split", "family"))
        evidence = question["evidence"]
        category = question["category"]
        if key in ids or split not in {"dev", "heldout"} or family_splits.setdefault(family, split) != split:
            raise ValueError(f"Invalid ID or family split: {key}")
        if not question["query"].strip() or not question["expected"].strip():
            raise ValueError(f"Missing question or expected answer: {key}")
        if category not in {"lookup", "paraphrase", "table", "comparison", "unanswerable"}:
            raise ValueError(f"Invalid category: {key}")
        if bool(evidence) == (category == "unanswerable"):
            raise ValueError(f"Invalid evidence for category: {key}")
        if category == "comparison" and len({item[0] for item in evidence}) < 2:
            raise ValueError(f"Comparison requires evidence from two revisions: {key}")
        if len({tuple(item) for item in evidence}) != len(evidence):
            raise ValueError(f"Duplicate evidence: {key}")
        for file, page, quote in evidence:
            doc, data = documents[file]
            if doc["family"] != family or not isinstance(page, int) or page < 1 or not quote.strip():
                raise ValueError(f"Invalid evidence location: {key}")
            if Path(file).suffix.lower() in {".md", ".txt"}:
                if page != 1 or normalize(quote) not in normalize(data.decode("utf-8")):
                    raise ValueError(f"Gold quote missing from source: {key}")
    if set(family_splits.values()) != {"dev", "heldout"}:
        raise ValueError("Both dev and heldout splits are required")
    return manifest, sha256(manifest_bytes), documents


def ranked_sources(contexts):
    return [
        {
            "rank": rank,
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "chunk_id": doc.metadata.get("chunk_id"),
            "content": doc.page_content,
        }
        for rank, doc in enumerate(contexts, 1)
    ]


def evidence_matches(question, sources, cutoff):
    matches = []
    for file, page, quote in question["evidence"]:
        matching = [
            source for source in sources[:cutoff]
            if source["source"] == file and normalize(quote) in normalize(source["content"])
        ]
        matches.append({
            "source": file,
            "page": page,
            "quote": quote,
            "ranks": [source["rank"] for source in matching],
            "ranks_with_matching_page_metadata": [
                source["rank"] for source in matching if source["page"] == page
            ],
        })
    return matches


def metrics(rows):
    valid = [row for row in rows if row["status"] == "ok"]
    answerable = [row for row in valid if row["evidence"]]
    comparisons = [row for row in answerable if row["category"] == "comparison"]
    recall = [
        sum(bool(item["ranks"]) for item in row["evidence"]) / len(row["evidence"])
        for row in answerable
    ]
    latency = sorted(row["latency_ms"] for row in valid)
    measured_costs = [row["cost_usd"] for row in valid if row["cost_usd"] is not None]
    return {
        "questions": len(rows),
        "successful": len(valid),
        "failed": len(rows) - len(valid),
        "answerable_successful": len(answerable),
        "mean_evidence_recall_at_k": sum(recall) / len(recall) if recall else None,
        "comparisons_with_all_evidence": sum(all(item["ranks"] for item in row["evidence"]) for row in comparisons),
        "comparisons_successful": len(comparisons),
        "p95_latency_ms": latency[math.ceil(0.95 * len(latency)) - 1] if latency else None,
        "questions_with_cost": len(measured_costs),
        "mean_cost_usd": sum(measured_costs) / len(valid) if valid and len(measured_costs) == len(valid) else None,
    }


def run(args, manifest, manifest_hash, documents):
    from langchain_core.callbacks import BaseCallbackHandler

    class Trace(BaseCallbackHandler):
        def __init__(self):
            self.ranks = []
            self.calls = []
            self.errors = []
            self.http_statuses = []
            self.nodes = {}

        def on_chain_start(self, serialized, inputs, *, run_id, name=None, **kwargs):
            if name in {"retrieve", "rerank"}:
                self.nodes[run_id] = name

        def on_chain_end(self, outputs, *, run_id, **kwargs):
            node = self.nodes.pop(run_id, None)
            if node and isinstance(outputs, dict) and "contexts" in outputs:
                self.ranks.append({"stage": node, "sources": ranked_sources(outputs["contexts"])})

        def on_llm_end(self, response, **kwargs):
            for generations in response.generations:
                if not generations:
                    continue
                message = getattr(generations[0], "message", None)
                output = response.llm_output or {}
                raw_usage = output.get("token_usage") or {}
                self.calls.append({
                    "model": output.get("model_name"),
                    "tokens": getattr(message, "usage_metadata", None) or raw_usage or None,
                    "cost_usd": raw_usage.get("cost"),
                })

        def on_llm_error(self, error, **kwargs):
            self.errors.append(type(error).__name__)
            if isinstance(getattr(error, "status_code", None), int):
                self.http_statuses.append(error.status_code)

    from app.core.config import get_settings
    from app.services.ingestion import IngestionService
    from app.workflow.graph import QueryWorkflow

    settings = get_settings()
    if args.model:
        settings.llm_model = args.model
    if not settings.openrouter_api_key or settings.llm_model == "openrouter/auto" and not args.allow_auto:
        raise ValueError("Configure an API key and a fixed model, or pass --allow-auto for a pilot.")
    out = args.output.resolve()
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    settings.vector_db_dir = str(out / "chroma")
    settings.upload_dir = str(out / "uploads")
    config = settings.model_dump(exclude={"openrouter_api_key", "llm_base_url", "ssl_ca_bundle", "tracking_db_path"})
    deps = ["chromadb", "langgraph", "langchain-core", "langchain-openai", "sentence-transformers", "torch", "pymupdf4llm"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = {
        "benchmark": manifest["name"],
        "manifest_sha256": manifest_hash,
        "documents": [{**doc, "sha256": sha256(data)} for doc, data in documents.values()],
        "git_commit": commit,
        "tracked_worktree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"])),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "dependencies": {dep: importlib.metadata.version(dep) for dep in deps},
        "settings": config,
        "split": args.split,
        "cutoff": args.cutoff,
    }
    questions = [q for q in manifest["questions"] if args.split == "all" or q["split"] == args.split]
    if args.scope_comparisons:
        metadata["scope_comparisons"] = True

    def query_options(question):
        if not args.scope_comparisons or question["category"] != "comparison":
            return {}
        from app.services.vector_store import get_vector_store

        filenames = dict.fromkeys(file for file, _, _ in question["evidence"])
        if len(filenames) != 2:
            raise ValueError(f"{question['id']} must specify exactly two reference revisions")
        store = get_vector_store()
        pair = tuple(
            store.get(where={"source": name}, limit=1, include=["metadatas"])["metadatas"][0]["revision_id"]
            for name in filenames
        )
        return {"compare_revision_ids": pair}

    run_path = out / "run.json"
    results_path = out / "questions.jsonl"
    if args.resume:
        from app.services.retrieval import get_reranker

        previous = json.loads(run_path.read_text(encoding="utf-8"))
        if bool(previous.get("scope_comparisons")) != args.scope_comparisons or any(
            previous.get(key) != value for key, value in metadata.items()
        ):
            raise ValueError("Resume requires the original manifest, split, cutoff, environment, and model settings.")
        if (out / "summary.json").exists():
            raise ValueError("This run already has a completed summary.")
        if not (out / "chroma" / "chroma.sqlite3").is_file():
            raise ValueError("The original benchmark index is missing.")
        rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()]
        if not rows or [row["id"] for row in rows] != [question["id"] for question in questions[:len(rows)]]:
            raise ValueError("Saved results must be a nonempty prefix of the requested questions.")
        workflow = QueryWorkflow()
        if len(rows) < len(questions):
            get_reranker()
            previous.setdefault("resumed_after_questions", []).append(len(rows))
            run_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
    else:
        run_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        ingestion = IngestionService()
        for file, (_, data) in documents.items():
            ingestion.ingest_file(file, data)
        started = time.perf_counter()
        workflow = QueryWorkflow()
        cold = Trace()
        cold_result = workflow.run(questions[0]["query"], config={"callbacks": [cold]}, **query_options(questions[0]))
        (out / "first_query.json").write_text(json.dumps({
            "id": questions[0]["id"],
            "latency_ms": (time.perf_counter() - started) * 1000,
            "prompt_version": cold_result["prompt_version"],
            "generation_status": cold_result["meta"].get("generation_status"),
            "calls": cold.calls,
            "errors": cold.errors,
            "http_statuses": cold.http_statuses,
        }, indent=2), encoding="utf-8")
        if cold_result["meta"].get("generation_status") == "generation_failed":
            raise RuntimeError("The first query fell back after generation failed. Check the local provider configuration.")
        rows = []

    offset = len(rows)
    with results_path.open("a" if args.resume else "w", encoding="utf-8") as results:
        for index, question in enumerate(questions[offset:], offset + 1):
            started = time.perf_counter()
            trace = Trace()
            result = workflow.run(question["query"], config={"callbacks": [trace]}, **query_options(question))
            wall_ms = (time.perf_counter() - started) * 1000
            sources = ranked_sources(result["contexts"])
            costs = [call["cost_usd"] for call in trace.calls]
            row = {
                **question, "answer": result["answer"], "sources": sources, "stage_ranks": trace.ranks,
                "evidence": evidence_matches(question, sources, args.cutoff),
                "latency_ms": wall_ms, "workflow_latency_ms": result["meta"]["latency_ms"],
                "prompt_version": result["prompt_version"], "retries": result["retries_used"],
                "status": result["meta"].get("generation_status", "ok"),
                "calls": trace.calls, "call_errors": trace.errors,
                "http_statuses": trace.http_statuses,
                "cost_usd": sum(costs) if costs and None not in costs and not trace.errors else None,
            }
            comparison = result["meta"].get("comparison")
            if comparison is not None:
                row["comparison"] = comparison.model_dump()
                row["comparison_trace"] = result["meta"]["comparison_trace"]
            rows.append(row)
            results.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.flush()
            print(f"[{index}/{len(questions)}] {row['id']}: {row['status']} ({wall_ms / 1000:.1f}s)", flush=True)
            comparison_failed = comparison is not None and comparison.status == "insufficient_evidence"
            if 402 in trace.http_statuses and (row["status"] == "generation_failed" or comparison_failed):
                raise RuntimeError("The provider returned HTTP 402. Results are saved in the run checkpoint.")
    review = [
        {"id": row["id"], "abstained": None, "supported_claims": None, "checked_claims": None, "answer_correct": None}
        for row in rows if row["status"] == "ok"
    ]
    groups = {key: metrics([row for row in rows if row["category"] == key]) for key in sorted({row["category"] for row in rows})}
    families = {key: metrics([row for row in rows if row["family"] == key]) for key in sorted({row["family"] for row in rows})}
    summary = {"overall": metrics(rows), "by_category": groups, "by_family": families}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "review.json").write_text(json.dumps(review, indent=2), encoding="utf-8")
    print(out)


def score_review(output):
    rows = [json.loads(line) for line in (output / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    successful = {row["id"]: row for row in rows if row["status"] == "ok"}
    review = json.loads((output / "review.json").read_text(encoding="utf-8"))
    if len(review) != len(successful) or {item["id"] for item in review} != set(successful):
        raise ValueError("Review must include every successful question exactly once.")
    checked = supported = correct_abstentions = erroneous_abstentions = unanswerable = 0
    correct = correctness_reviewed = 0
    for item in review:
        abstained, passed, total = (item[key] for key in ("abstained", "supported_claims", "checked_claims"))
        if type(abstained) is not bool or type(passed) is not int or type(total) is not int or not 0 <= passed <= total:
            raise ValueError(f"Incomplete or invalid review for {item['id']}")
        answer_correct = item.get("answer_correct")
        if answer_correct is not None:
            if type(answer_correct) is not bool:
                raise ValueError(f"Invalid answer correctness for {item['id']}")
            correct += answer_correct
            correctness_reviewed += 1
        checked += total
        supported += passed
        if successful[item["id"]]["evidence"]:
            erroneous_abstentions += abstained
        else:
            unanswerable += 1
            correct_abstentions += abstained
    summary = {
        "claim_citation_support": {"supported": supported, "checked": checked},
        "correct_abstentions": {"count": correct_abstentions, "total": unanswerable},
        "erroneous_abstentions": {"count": erroneous_abstentions, "total": len(successful) - unanswerable},
    }
    if correctness_reviewed:
        summary["answer_correctness"] = {"correct": correct, "reviewed": correctness_reviewed}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/pilot/manifest.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--cutoff", type=int, default=5)
    parser.add_argument("--model")
    parser.add_argument("--allow-auto", action="store_true")
    parser.add_argument("--scope-comparisons", action="store_true", help="Pass the gold revision pair to comparison questions.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--score-review", action="store_true")
    mode.add_argument("--resume", action="store_true", help="Continue an interrupted run in its existing output directory.")
    args = parser.parse_args()
    if not args.validate and not args.output:
        parser.error("--output is required")
    if args.cutoff < 1:
        parser.error("--cutoff must be positive")
    if args.score_review:
        print(json.dumps(score_review(args.output), indent=2))
        return
    manifest, manifest_hash, documents = load_benchmark(args.manifest)
    if args.validate:
        print(f"{manifest['name']}: {len(documents)} documents, {len(manifest['questions'])} questions, SHA-256 {manifest_hash}")
        return
    run(args, manifest, manifest_hash, documents)


if __name__ == "__main__":
    main()
