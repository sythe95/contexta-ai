from pathlib import Path
from langchain_core.documents import Document

try:
    import pymupdf4llm
except ImportError:
    pymupdf4llm = None

from langchain_community.document_loaders import TextLoader

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}

def load_document(file_path: str) -> list[Document]:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix}")

    # --- NEW: Markdown-First PDF Loading ---
    if suffix == ".pdf":
        if pymupdf4llm is None:
            raise ImportError("Please run: pip install pymupdf4llm")
        
        pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
        return [
            Document(page_content=page["text"], metadata={"source": str(path), "page": number})
            for number, page in enumerate(pages, 1)
        ]

    return TextLoader(str(path), encoding="utf-8").load()
