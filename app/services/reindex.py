"""Build a separate index generation from the currently indexed original files."""

import argparse
import json
from pathlib import Path
from pathlib import PureWindowsPath

from chromadb import PersistentClient

from app.core.config import get_settings
from app.services.ingestion import IngestionService, page_index_path
from app.services.vector_store import get_vector_store


def build_generation(output: Path) -> dict:
    settings = get_settings()
    source_index = Path(settings.vector_db_dir).resolve()
    source_uploads = Path(settings.upload_dir).resolve()
    output = output.resolve()
    if not (source_index / "chroma.sqlite3").is_file():
        raise ValueError("The configured source index does not exist")
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in (source_index, source_uploads)):
        raise ValueError("The generation directory must be separate from the active index and uploads")

    collection = PersistentClient(path=str(source_index)).get_collection("rag_documents")
    originals = {}
    for offset in range(0, collection.count(), 1000):
        rows = collection.get(limit=1000, offset=offset, include=["metadatas"])
        for metadata in rows["metadatas"]:
            if metadata and metadata.get("stored_path"):
                originals.setdefault(metadata["stored_path"], metadata)
    if not originals:
        raise ValueError("The configured index has no source files")

    output.mkdir(parents=True, exist_ok=False)
    settings.vector_db_dir = str(output / "chroma")
    settings.upload_dir = str(output / "uploads")
    ingestion = IngestionService()
    store = get_vector_store()
    files = []
    for old_path, metadata in originals.items():
        original = Path(old_path).resolve()
        if not original.is_relative_to(source_uploads) or not original.is_file():
            # The old index may have been written under a different mount path.
            original = (source_uploads / PureWindowsPath(old_path).name).resolve()
        try:
            if not original.is_relative_to(source_uploads):
                raise ValueError("Original file is outside the configured upload directory")
            filename = metadata.get("source") or original.name
            count, staged_path = ingestion.ingest_file(filename, original.read_bytes(), metadata.get("document_id"))
            staged = Path(staged_path)
            indexed = store.get(where={"stored_path": staged_path}, include=["metadatas", "documents"])
            pages = json.loads(page_index_path(staged).read_text(encoding="utf-8"))
            if len(indexed["ids"]) != count:
                raise ValueError("Passage count mismatch")
            for passage_id, text, meta in zip(indexed["ids"], indexed["documents"], indexed["metadatas"]):
                passage = pages[str(meta["page"])][meta["start_offset"]:meta["end_offset"]]
                expected = f"[Document Section: {meta['section_path']}]\n\n{passage}" if meta["section_path"] else passage
                if passage_id != meta["passage_id"] or not passage or expected != text:
                    raise ValueError("Passage identity or location did not verify")
            files.append({"original": old_path, "staged": staged_path, "chunks": count})
        except Exception as exc:
            files.append({"original": old_path, "error": str(exc)})

    report = {
        "ready": all("error" not in entry for entry in files),
        "source_index": str(source_index),
        "vector_db_dir": settings.vector_db_dir,
        "upload_dir": settings.upload_dir,
        "indexed_passages": store._collection.count(),
        "files": files,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = build_generation(args.output)
    print(f"Indexed {report['indexed_passages']} passages. Verified: {report['ready']}. See {args.output / 'report.json'}.")
    raise SystemExit(0 if report["ready"] else 1)
