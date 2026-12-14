from ssl import SSLCertVerificationError
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.api.routes import router
from app.core.config import get_settings
from app.services.rag import RAGService
from app.workflow.graph import QueryWorkflow


class GenerationRecoveryTest(TestCase):
    def test_certificate_failure_never_retries_without_verification(self):
        provider = Mock(side_effect=SSLCertVerificationError("certificate verify failed"))
        with (
            patch.object(get_settings(), "ssl_verify", True),
            patch.object(RAGService, "_build_llm", return_value=RunnableLambda(provider)),
            patch("app.services.rag.httpx.Client") as http_client,
            self.assertLogs("app.services.rag", level="ERROR"),
        ):
            _, prompt_version = RAGService().generate("What is the deadline?", [])

        self.assertEqual(prompt_version, "v2-fallback")
        provider.assert_called_once()
        http_client.assert_not_called()

    def ask(self, responses, *, max_retries=3, min_confidence=0.0):
        app = FastAPI()
        app.include_router(router)
        settings = get_settings()
        provider = Mock(side_effect=responses)
        docs = [
            Document(
                page_content=text,
                metadata={"stored_path": "manual.txt", "source": "manual.txt", "chunk_id": index},
            )
            for index, text in enumerate(("The deadline is 30 days.", "Extensions require approval.", "Office hours."))
        ]
        neighbor = Document(page_content="LONG NEIGHBOR " * 300, metadata={"chunk_id": -1})
        with (
            patch.object(settings, "max_retries", max_retries),
            patch.object(settings, "min_confidence", min_confidence),
            patch.object(RAGService, "_build_llm", return_value=RunnableLambda(provider)),
            patch.object(RAGService, "retrieve", return_value=docs),
            patch("app.services.retrieval.rerank_documents", return_value=docs),
            patch("app.services.vector_store.get_chunks_by_ids", return_value=[neighbor, *docs]),
            patch("app.api.routes.get_tracker"),
            patch("app.api.routes.get_workflow", return_value=QueryWorkflow()),
            TestClient(app) as client,
        ):
            response = client.post("/query", json={"query": "What is the deadline?", "revision_id": "manual"})
        self.assertEqual(response.status_code, 200)
        return response.json(), [call.args[0].to_string() for call in provider.call_args_list]

    def test_recovers_from_blank_or_truncated_output_with_smaller_evidence(self):
        for incomplete in (
            AIMessage(content="  \n"),
            AIMessage(content=[{"type": "reasoning", "reasoning": "Internal reasoning only"}]),
            AIMessage(content="The deadline is", response_metadata={"finish_reason": "length"}),
            AIMessage(content="See appendix."),
        ):
            with self.subTest(incomplete=incomplete):
                body, prompts = self.ask([incomplete, AIMessage(content="The deadline is 30 days.")])
                self.assertEqual(body["answer"], "The deadline is 30 days.")
                self.assertEqual(body["generation_status"], "ok")
                self.assertEqual(body["retries_used"], 1)
                self.assertEqual(len(prompts), 2)
                self.assertIn("LONG NEIGHBOR", prompts[0])
                self.assertNotIn("LONG NEIGHBOR", prompts[1])
                self.assertIn("The deadline is 30 days.", prompts[1])
                self.assertEqual(len(body["source_context"]), 2)

    def test_exhausted_retry_returns_failure_with_sources(self):
        body, prompts = self.ask([AIMessage(content=""), AIMessage(content=" ")])
        self.assertEqual(body["generation_status"], "generation_failed")
        self.assertIn("did not return a complete answer", body["answer"])
        self.assertEqual(body["confidence"], 0)
        self.assertEqual(body["retries_used"], 1)
        self.assertEqual(len(prompts), 2)
        self.assertTrue(body["source_context"])

    def test_disabled_retry_reports_failure_immediately(self):
        body, prompts = self.ask([AIMessage(content="")], max_retries=0)
        self.assertEqual(body["generation_status"], "generation_failed")
        self.assertEqual(body["retries_used"], 0)
        self.assertEqual(len(prompts), 1)

    def test_explicit_abstention_is_a_generated_answer(self):
        answer = "The source does not specify the deadline."
        body, prompts = self.ask([AIMessage(content=answer)])
        self.assertEqual(body["answer"], answer)
        self.assertEqual(body["generation_status"], "ok")
        self.assertEqual(len(prompts), 1)

    def test_blank_confidence_retry_preserves_previous_answer(self):
        answer = "There is insufficient information."
        body, prompts = self.ask([AIMessage(content=answer), AIMessage(content="")], min_confidence=0.95)
        self.assertEqual(body["answer"], answer)
        self.assertEqual(body["generation_status"], "ok")
        self.assertEqual(len(prompts), 2)
