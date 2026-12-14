from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pymupdf
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app.api.routes import get_ingestion_service, router
from app.core.config import get_settings
from app.services.vector_store import get_vector_store


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def manual(amount, unit="days"):
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 70), "Relay maintenance manual")
        pdf.new_page().insert_text((50, 70), f"Return the inspection form within {amount} {unit}.")
        return pdf.tobytes()


class RevisionIngestionTest(TestCase):
    def test_upload_duplicate_and_resolve_both_pdf_revisions(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            app = FastAPI()
            app.include_router(router)
            settings = get_settings()
            get_vector_store.cache_clear()
            get_ingestion_service.cache_clear()
            try:
                with (
                    patch.object(settings, "upload_dir", str(root / "uploads")),
                    patch.object(settings, "vector_db_dir", str(root / "chroma")),
                    patch("app.services.vector_store.get_embeddings", return_value=TestEmbeddings()),
                    patch("app.api.routes.pregenerate_and_cache_summary_sync"),
                    TestClient(app) as client,
                ):
                    earlier, later = manual(10), manual(20)
                    first = client.post("/upload", files={"file": ("manual.pdf", earlier)})
                    self.assertEqual(first.status_code, 200, first.text)
                    original = client.get("/api/files").json()[0]
                    document_id = original["document_id"]
                    linked = client.post(
                        "/upload", files={"file": ("manual-updated.pdf", later)},
                        data={"document_id": document_id},
                    )
                    self.assertEqual(linked.status_code, 200, linked.text)
                    for content, filename, form in (
                        (earlier, "manual.pdf", {}),
                        (later, "manual-updated.pdf", {"document_id": document_id}),
                    ):
                        duplicate = client.post("/upload", files={"file": (filename, content)}, data=form)
                        self.assertEqual(duplicate.status_code, 200, duplicate.text)
                    self.assertEqual(get_vector_store()._collection.count(), 4)
                    files = client.get("/api/files").json()
                    self.assertEqual(len(files), 2)
                    self.assertEqual({item["document_id"] for item in files}, {document_id})
                    self.assertEqual(len({item["revision_id"] for item in files}), 2)
                    get_vector_store.cache_clear()
                    get_ingestion_service.cache_clear()

                    for item, days in ((original, 10), (next(file for file in files if file["filename"] != original["filename"]), 20)):
                        rows = get_vector_store().get(
                            where={"$and": [{"revision_id": item["revision_id"]}, {"page": 2}]},
                            include=["metadatas"],
                        )
                        self.assertEqual(len(rows["ids"]), 1)
                        passage_id = rows["ids"][0]
                        response = client.get("/api/files/preview", params={"passage_id": passage_id})
                        self.assertEqual(response.status_code, 200, response.text)
                        preview = response.json()
                        position = preview["passage"]
                        self.assertEqual(position["page"], 2)
                        self.assertEqual(position["passage_id"], passage_id)
                        self.assertIn(f"{days} days", preview["highlight"])
                        self.assertEqual(
                            preview["highlight"], preview["content"][position["start_offset"]:position["end_offset"]],
                        )
                        self.assertNotIn("Relay maintenance manual", preview["content"])

                    removed = client.delete("/api/files", params={"stored_path": original["stored_path"]})
                    self.assertEqual(removed.status_code, 200, removed.text)
                    self.assertEqual(get_vector_store()._collection.count(), 2)
                    self.assertFalse(Path(original["stored_path"]).exists())
            finally:
                get_vector_store.cache_clear()
                get_ingestion_service.cache_clear()
