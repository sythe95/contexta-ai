import os
import uuid
import re
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.core.config import get_settings
from app.services.document_loader import load_document
from app.services.vector_store import get_vector_store

class IngestionService:
    def __init__(self) -> None:
        self.settings = get_settings()
        
        # 1. Smart Markdown Splitter
        headers_to_split_on = [
            ("#", "Header_1"),
            ("##", "Header_2"),
            ("###", "Header_3"),
            ("####", "Header_4"),
        ]
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False
        )
        
        # 2. Fallback Splitter (if a section is still too large)
        self.fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

    def ingest_file(self, filename: str, raw_bytes: bytes) -> int:
        os.makedirs(self.settings.upload_dir, exist_ok=True)
        safe_name = f"{uuid.uuid4()}_{filename}"
        file_path = Path(self.settings.upload_dir) / safe_name
        file_path.write_bytes(raw_bytes)

        # Load as Markdown pages
        page_documents = load_document(str(file_path))
        all_final_chunks = []

        for page_doc in page_documents:
            # Split by headers first
            md_splits = self.markdown_splitter.split_text(page_doc.page_content)
            
            # Apply length constraints
            final_chunks = self.fallback_splitter.split_documents(md_splits)

            for chunk in final_chunks:
                # Build Context Breadcrumb
                h1 = chunk.metadata.get('Header_1', '')
                h2 = chunk.metadata.get('Header_2', '')
                h3 = chunk.metadata.get('Header_3', '')
                breadcrumb = " > ".join(filter(None, [h1, h2, h3]))
                
                # INJECT BREADCRUMB INTO TEXT
                if breadcrumb:
                    chunk.page_content = f"[Document Section: {breadcrumb}]\n\n{chunk.page_content}"

                # Add Standard Metadata
                chunk.metadata["source"] = filename
                chunk.metadata["stored_path"] = str(file_path)
                chunk.metadata["page"] = page_doc.metadata.get("page", 1)
                
                # --- NEW: FORMULA DETECTION ---
                # Detects equations or percentages (e.g., "Tax = A + B", or "15%")
                if re.search(r"(=.*\+|=.*-|\b\d+%)", chunk.page_content):
                    chunk.metadata["has_formula"] = True
                    
                # Detect Table of Contents
                content_lower = chunk.page_content.lower()
                if any(phrase in content_lower for phrase in ["table of contents", "index", "arrangement of clauses"]):
                    chunk.metadata["is_toc"] = True
                
                all_final_chunks.append(chunk)

        # Assign chunk IDs
        for idx, chunk in enumerate(all_final_chunks):
            chunk.metadata["chunk_id"] = idx

        vector_store = get_vector_store()
        vector_store.add_documents(all_final_chunks)
        return len(all_final_chunks), str(file_path)