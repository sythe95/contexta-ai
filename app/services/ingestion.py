import hashlib
import json
import os
import re
from pathlib import Path
from threading import RLock
from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.services.document_loader import SUPPORTED_SUFFIXES, load_document
from app.services.lexical_index import INDEX_LOCK, index_documents
from app.services.vector_store import get_vector_store


PARSER_VERSION = "page-markdown-v1"
UPLOAD_LOCK = RLock()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def page_index_path(original: Path) -> Path:
    return original.with_suffix(original.suffix + ".pages.json")


def load_extracted_pages(stored_path: str) -> dict[str, str]:
    return json.loads(page_index_path(Path(stored_path)).read_text(encoding="utf-8"))


def atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class IngestionService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#" * depth, f"Header_{depth}") for depth in range(1, 5)],
            strip_headers=False,
        )
        self.fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            add_start_index=True,
        )

    def _extract(self, original: Path, metadata: dict) -> tuple[list[Document], dict[int, str]]:
        chunks = []
        pages = {}
        for page in load_document(str(original)):
            page_number = page.metadata.get("page", 1)
            sections = self.markdown_splitter.split_text(page.page_content)
            pages[page_number] = "\n\n".join(section.page_content for section in sections)
            offset = 0
            for section in sections:
                breadcrumb = " > ".join(
                    section.metadata[key] for key in ("Header_1", "Header_2", "Header_3", "Header_4")
                    if section.metadata.get(key)
                )
                for chunk in self.fallback_splitter.split_documents([section]):
                    text = chunk.page_content
                    start = offset + chunk.metadata.pop("start_index")
                    end = start + len(text)
                    if start < offset or pages[page_number][start:end] != text:
                        raise ValueError("Unable to locate a passage in the extracted page")
                    passage_id = digest(f"{metadata['revision_id']}:{PARSER_VERSION}:{page_number}:{start}:{end}".encode())
                    chunk.metadata.update(
                        metadata, page=page_number, start_offset=start, end_offset=end,
                        section_path=breadcrumb, passage_id=passage_id, chunk_id=len(chunks),
                    )
                    if breadcrumb:
                        chunk.page_content = f"[Document Section: {breadcrumb}]\n\n{text}"
                    if re.search(r"(=.*\+|=.*-|\b\d+%)", text):
                        chunk.metadata["has_formula"] = True
                    if any(phrase in text.lower() for phrase in ("table of contents", "index", "arrangement of clauses")):
                        chunk.metadata["is_toc"] = True
                    chunks.append(chunk)
                offset += len(section.page_content) + 2
        if not chunks:
            raise ValueError("No indexable text found in this document")
        return chunks, pages

    def ingest_file(self, filename: str, raw_bytes: bytes, document_id: str | None = None) -> tuple[int, str]:
        suffix = Path(filename).suffix.lower()
        if not filename or "/" in filename or "\\" in filename or suffix not in SUPPORTED_SUFFIXES:
            raise ValueError("A PDF, TXT, or Markdown filename is required")
        if not raw_bytes:
            raise ValueError("Uploaded file is empty")
        if document_id is None:
            document_id = digest(filename.casefold().encode("utf-8"))
        if not re.fullmatch(r"[0-9a-f]{64}", document_id):
            raise ValueError("Invalid document ID")
        content_hash = digest(raw_bytes)
        revision_id = digest(f"{document_id}:{content_hash}".encode())
        directory = Path(self.settings.upload_dir)
        original = directory / f"{revision_id}{suffix}"
        with UPLOAD_LOCK:
            store = get_vector_store()
            existing = store.get(where={"revision_id": revision_id}, include=["metadatas"])
            if existing["ids"]:
                stored_path = Path(existing["metadatas"][0]["stored_path"])
                if stored_path.is_file() and page_index_path(stored_path).is_file():
                    return len(existing["ids"]), str(stored_path)
                # A retry can repair missing source files for an existing revision.
                original = stored_path
            original.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(original, raw_bytes)
            pages_file = page_index_path(original)
            try:
                chunks, pages = self._extract(original, {
                    "source": existing["metadatas"][0]["source"] if existing["ids"] else filename,
                    "stored_path": str(original),
                    "document_id": document_id, "revision_id": revision_id,
                    "content_sha256": content_hash, "parser_version": PARSER_VERSION,
                })
                atomic_write(pages_file, json.dumps(pages, ensure_ascii=False).encode("utf-8"))
                index_documents(store, chunks, [chunk.metadata["passage_id"] for chunk in chunks])
            except Exception:
                if not existing["ids"]:
                    with INDEX_LOCK:
                        store.delete(where={"revision_id": revision_id})
                    pages_file.unlink(missing_ok=True)
                    original.unlink(missing_ok=True)
                raise
        return len(chunks), str(original)
