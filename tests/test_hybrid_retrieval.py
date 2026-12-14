import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core.config import get_settings
from app.services.lexical_index import delete_documents, index_documents, lexical_search
from app.services.rag import RAGService
from app.services.retrieval import reciprocal_rank_fusion
from test_revision_ingestion import TestEmbeddings


class HybridRetrievalTest(TestCase):
    def test_revision_filters_and_recovery_from_interrupted_index_update(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            store = Chroma(collection_name="rag_documents", persist_directory=directory, embedding_function=TestEmbeddings())
            first = Document(page_content="Relay RLY-047 takes 10 days", metadata={"document_id": "relay", "revision_id": "earlier"})
            second = Document(page_content="Relay RLY-047 takes 20 days", metadata={"document_id": "relay", "revision_id": "later"})
            other = Document(page_content="Relay RLY-047 takes 30 days", metadata={"document_id": "other", "revision_id": "other"})
            with (
                patch.object(get_settings(), "vector_db_dir", directory),
                patch("app.services.rag.get_vector_store", return_value=store),
                patch.object(RAGService, "_build_llm", return_value=None),
            ):
                # Old indices are derived from Chroma on the first query.
                store.add_documents([first], ids=["first"])
                self.assertEqual([hit.id for hit in lexical_search(store, "RLY-047", 10, {})], ["first"])
                index_documents(store, [second, other], ["second", "other"])
                rag = RAGService()
                self.assertEqual(
                    {hit.id for hit in rag.retrieve("RLY-047", document_id="relay")},
                    {"first", "second"},
                )
                self.assertEqual(
                    [hit.id for hit in rag.retrieve("RLY-047", document_id="relay", revision_id="later")],
                    ["second"],
                )
                self.assertEqual(rag.retrieve("RLY-047", document_id="other", revision_id="later"), [])
                self.assertEqual(lexical_search(store, '"missing" OR *', 10, {}), [])

                with sqlite3.connect(Path(directory) / "lexical.sqlite3") as db:
                    db.execute("UPDATE index_state SET dirty=1")
                # Simulate a Chroma write that reached disk without its paired lexical write.
                store.add_documents(
                    [Document(page_content="Replacement identifier BOLT-778")], ids=["second"],
                )
                self.assertEqual([hit.id for hit in lexical_search(store, "BOLT-778", 10, {})], ["second"])
                with sqlite3.connect(Path(directory) / "lexical.sqlite3") as db:
                    self.assertEqual(db.execute("SELECT dirty FROM index_state").fetchone(), (0,))
                delete_documents(store, {"document_id": "relay"})
                self.assertEqual(
                    [hit.id for hit in lexical_search(store, "RLY-047", 10, {})], ["other"],
                )

    def test_fusion_uses_passage_identity_across_rankings(self):
        first, second, third = (Document(id=key, page_content=key) for key in ("a", "b", "c"))
        self.assertEqual(
            [hit.id for hit in reciprocal_rank_fusion([first, second], [third, second], 3)],
            ["b", "a", "c"],
        )
