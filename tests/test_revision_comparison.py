import json
import re
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.api.routes import get_ingestion_service, get_tracker, get_workflow, router
from app.core.config import get_settings
from app.models.schemas import RevisionChoice
from app.services.comparison import _evidence_question, _excerpts, _rank_excerpts, _select, _shared_topics, _verify
from app.services.rag import RAGService
from app.services.vector_store import get_vector_store
from app.workflow.graph import QueryWorkflow
from test_revision_ingestion import TestEmbeddings, manual


class RevisionComparisonTest(TestCase):
    def test_retry_uses_primary_question_for_a_single_release_follow_up(self):
        primary = "Compare the PostgreSQL 16 and 17 release highlights for SQL/JSON."
        query = f"{primary} Which version highlights data-to-table conversion?"
        self.assertEqual(_evidence_question(query), query)
        self.assertEqual(_evidence_question(query, counterpart_retry=True), primary)
        both = f"{primary} Which version highlights constructors, and which highlights JSON_TABLE?"
        self.assertEqual(_evidence_question(both, counterpart_retry=True), both)

    def test_reindex_is_not_a_document_outline_request(self):
        for query, intent in (
            ("How can I rebuild system catalog indexes after the change to REINDEX DATABASE?", "definition"),
            ("Show the table of contents", "structure"),
        ):
            with self.subTest(query=query):
                result = QueryWorkflow._rewrite_query(Mock(), {"query": query})
                self.assertEqual(result["meta"]["intent"], intent)

    def test_shared_topic_excludes_the_revision_names_and_keeps_python(self):
        query = "Compare Python versions in Django 5.1 and 5.2. Which version was added?"
        self.assertEqual(_shared_topics(query, ["django-5.1.txt", "django-5.2.txt"]), {"python"})
        self.assertEqual(_shared_topics("Which release mentions the Fish fix?", ["click.txt"]), set())

    def test_rejects_off_topic_excerpts_and_invented_values(self):
        text = "Django 4.2 support ends in April 2026.\n\nDjango 5.2 supports Python 3.13."
        doc = Document(page_content=text, metadata={"revision_id": "later", "source": "django-5.2.txt", "page": 1})
        question = "What Python version is supported?"
        with patch("app.services.comparison.rerank_documents", side_effect=lambda _q, docs, top_k: docs[:top_k]):
            ranked = _rank_excerpts(question, {"later": {"passage": (doc, text)}}, {"python"})
        with patch("app.services.comparison._invoke", return_value={"excerpt_ids": [1]}) as invoke:
            proposals = _select(Mock(), question, ranked, None, {})
        self.assertEqual(invoke.call_args.args[3]["revisions"][0]["excerpts"], [[1, "Django 5.2 supports Python 3.13."]])
        with patch("app.services.comparison._invoke", return_value={
            "accepted": [{"id": 1, "support": "Django 5.2 supports Python 3.13.", "value": "3.14"}, {"id": 2}],
            "assessment": "undetermined",
            "coverage": [{"side": 1, "facts": [{"fact": "Python version", "id": 1}]}],
        }) as invoke:
            primary = "Compare the Python versions supported in Django 5.1 and 5.2."
            approved, _, coverage = _verify(
                Mock(), f"{primary} Which version was added?", proposals, None, {},
                choices=[RevisionChoice(revision_id="later", source="django-5.2.txt")],
            )
        self.assertEqual(invoke.call_args.args[1], primary)
        self.assertEqual(approved, {})
        self.assertEqual(coverage, {"later": {"Python version": False}})

    def test_excerpt_boundaries_preserve_wrapped_sentences_and_table_rows(self):
        self.assertEqual(
            _excerpts("Release date:\n2024-09-26\n\nUse 1.5 hours. Keep the record.\n| Domestic | 30 minutes |\n| Export | 1 hour |"),
            ["Release date:\n2024-09-26", "Use 1.5 hours.", "Keep the record.",
             "| Domestic | 30 minutes |", "| Export | 1 hour |"],
        )

    def test_restructuredtext_excerpts_keep_values_with_their_own_setting_or_row(self):
        settings = (
            ".. py:data:: COOKIE_DOMAIN\n\n    Default: None\n\n"
            ".. py:data:: SESSION_LIFETIME\n\n    Controls when the session expires.\n"
        )
        table = "======  =======\nName    Minimum\n======  =======\nArrow   2.0\nZstd    1.8\n======  ======="
        self.assertEqual(_excerpts(settings), [
            ".. py:data:: COOKIE_DOMAIN\n\n    Default: None",
            ".. py:data:: SESSION_LIFETIME\n\n    Controls when the session expires.",
        ])
        self.assertEqual(_excerpts(table), ["Name    Minimum", "Arrow   2.0", "Zstd    1.8"])

    def test_coverage_requires_a_verified_id_from_the_correct_revision(self):
        text = "| Arrow | 2.0 |\n| Zstd | 1.8 |"
        source = "dependencies-v1.txt"
        page = {"revision_id": "earlier", "source": source, "page": 1}
        choices = [
            RevisionChoice(revision_id="earlier", source=source),
            RevisionChoice(revision_id="later", source="dependencies-v2.txt"),
        ]
        question = "Compare the Arrow minimum in both revisions."
        with patch("app.services.comparison.rerank_documents", side_effect=lambda _q, docs, top_k: docs[:top_k]):
            ranked = _rank_excerpts(question, {"earlier": {"passage": (Document(page_content=text, metadata=page), text)}}, set())
        with patch("app.services.comparison._invoke", return_value={"excerpt_ids": [1]}):
            proposals = _select(Mock(), question, ranked, None, {})
        reply = {
            "accepted": [{"id": 1, "support": "Zstd | 1.8"}],
            "coverage": [{"side": side, "facts": [{"fact": "Arrow minimum", "id": 1}]} for side in (1, 2)],
        }
        with patch("app.services.comparison._invoke", return_value=reply):
            approved, _, coverage = _verify(Mock(), question, proposals, None, {}, choices=choices)
            self.assertFalse(approved)
            self.assertEqual(coverage, {"earlier": {"Arrow minimum": False}, "later": {"Arrow minimum": False}})
            reply["accepted"][0]["support"] = "Arrow | 2.0"
            approved, _, coverage = _verify(Mock(), question, proposals, None, {}, choices=choices)
            self.assertTrue(approved)
            self.assertEqual(coverage, {"earlier": {"Arrow minimum": True}, "later": {"Arrow minimum": False}})

    def test_exact_passages_and_partial_comparison(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            root = Path(directory)
            app = FastAPI()
            app.include_router(router)
            settings = get_settings()
            model = Mock()
            get_vector_store.cache_clear()
            get_ingestion_service.cache_clear()
            get_workflow.cache_clear()
            get_tracker.cache_clear()
            try:
                with sqlite3.connect(root / "tracking.db") as db:
                    db.execute("""
                        CREATE TABLE query_logs (
                            id INTEGER PRIMARY KEY, created_at TEXT, query TEXT, answer TEXT,
                            score REAL, latency_ms INTEGER, prompt_version TEXT, retries_used INTEGER
                        )
                    """)
                    db.execute("INSERT INTO query_logs VALUES (1, '2020', 'old', 'old', 0, 0, 'v1', 0)")
                with (
                    patch.object(settings, "upload_dir", str(root / "uploads")),
                    patch.object(settings, "vector_db_dir", str(root / "chroma")),
                    patch.object(settings, "tracking_db_path", str(root / "tracking.db")),
                    patch("app.services.vector_store.get_embeddings", return_value=TestEmbeddings()),
                    patch("app.api.routes.pregenerate_and_cache_summary_sync"),
                    patch.object(RAGService, "_build_llm", return_value=model),
                    patch("app.services.comparison.rerank_documents", side_effect=lambda _q, docs, top_k: docs[:top_k]),
                    TestClient(app) as client,
                ):
                    for filename, amount, unit in (
                        ("relay-v1.pdf", 60, "minutes"),
                        ("relay-v2.pdf", 30, "minutes"),
                        ("relay-v3.pdf", 30, "hours"),
                    ):
                        upload = client.post("/upload", files={"file": (filename, manual(amount, unit))})
                        self.assertEqual(upload.status_code, 200, upload.text)
                    files = {item["filename"]: item["revision_id"] for item in client.get("/api/files").json()}
                    earlier, later, hours = (files[f"relay-v{number}.pdf"] for number in (1, 2, 3))

                    def respond(messages, **_kwargs):
                        payload = json.loads(messages[1].content)
                        if "quotations" in payload:
                            accepted = []
                            for item in payload["quotations"]:
                                value = re.search(r"\d+ (?:minutes?|hours?)", item["quote"])
                                if value and item["revision_id"] != hours:
                                    accepted.append({
                                        "id": item["id"], "support": item["quote"], "value": value[0],
                                        "property_anchor": "Return the inspection form within",
                                    })
                            values = {
                                int(value.split()[0]) * (60 if "hour" in value else 1)
                                for value in (item["value"] for item in accepted)
                            }
                            assessment = "changed" if len(values) > 1 else "unchanged"
                            accepted_ids = {item["id"] for item in accepted}
                            coverage = []
                            for side in payload["revisions"]:
                                alias = next((
                                    item["id"] for item in payload["quotations"]
                                    if item["revision_id"] == side["revision_id"] and item["id"] in accepted_ids
                                ), None)
                                facts = [{"fact": "Inspection deadline", "id": alias}]
                                if "extension" in payload["original_question"]:
                                    facts.append({"fact": "Extension requirement", "id": None})
                                coverage.append({"side": side["side"], "facts": facts})
                            return AIMessage(content=json.dumps({
                                "accepted": accepted, "assessment": assessment, "coverage": coverage,
                            }))
                        options = [(side["revision_id"], key, text)
                                   for side in payload["revisions"] for key, text in side["excerpts"]]
                        available = {
                            revision: key
                            for revision, key, text in options if "Return the inspection form" in text
                        }
                        if hours in available:
                            proposed = [available[hours], 999999, True, available[hours]]
                            if earlier in available:
                                proposed.append(available[earlier])
                            title = next(key for revision, key, text in options if revision == hours and "Relay maintenance manual" in text)
                            proposed.append(title)
                        else:
                            proposed = list(available.values())
                        return AIMessage(content=json.dumps({"excerpt_ids": proposed}))

                    model.invoke.side_effect = respond
                    question = "Compare the deadline in relay-v1.pdf and relay-v2.pdf."
                    answer = client.post("/query", json={"query": question})
                    self.assertEqual(answer.status_code, 200, answer.text)
                    body = answer.json()
                    comparison = body["comparison"]
                    self.assertEqual(comparison["status"], "complete")
                    self.assertEqual([side["revision_id"] for side in comparison["sides"]], [earlier, later])
                    self.assertEqual(len(body["source_context"]), 2)
                    self.assertEqual(comparison["finding"]["kind"], "changed")
                    self.assertEqual(comparison["finding"]["values"], ["60 minutes", "30 minutes"])
                    logged = client.get("/api/logs").json()
                    trace = logged[0]["comparison_trace"]
                    self.assertEqual([call["stage"] for call in trace["calls"]], ["select", "verify"])
                    self.assertEqual(logged[1]["query"], "old")
                    for side, minutes in zip(comparison["sides"], (60, 30)):
                        claim = side["claims"][0]
                        self.assertIn(f"{minutes} minutes", claim["quote"])
                        preview = client.get("/api/files/preview", params={"passage_id": claim["passage_id"]})
                        self.assertEqual(preview.status_code, 200)
                        self.assertEqual(preview.json()["passage"]["revision_id"], side["revision_id"])
                        self.assertEqual(preview.json()["passage"]["page"], 2)
                        self.assertIn(claim["quote"], preview.json()["highlight"])

                    verification_inputs = []

                    def truncate_first_verification(messages, **kwargs):
                        payload = json.loads(messages[1].content)
                        if "quotations" in payload:
                            verification_inputs.append(payload["quotations"])
                            if "max_tokens" not in kwargs:
                                return AIMessage(content='{"accepted": []}', response_metadata={"finish_reason": "length"})
                            self.assertEqual(kwargs["max_tokens"], 4096)
                        return respond(messages, **kwargs)

                    with patch.object(settings, "max_tokens", 2048), patch.object(settings, "max_retries", 1):
                        model.invoke.side_effect = truncate_first_verification
                        recovered = client.post("/query", json={"query": question}).json()
                    self.assertEqual(recovered["comparison"]["status"], "complete")
                    self.assertIsNone(recovered["comparison"]["verification_error"])
                    self.assertEqual(recovered["retries_used"], 1)
                    self.assertEqual(len(verification_inputs), 2)
                    self.assertEqual(verification_inputs[0], verification_inputs[1])

                    with patch.object(settings, "max_retries", 0):
                        interrupted = client.post("/query", json={"query": question}).json()["comparison"]
                    self.assertEqual(interrupted["status"], "insufficient_evidence")
                    self.assertEqual(interrupted["verification_error"], "output_limit")
                    model.invoke.side_effect = respond

                    distinct = client.post("/query", json={
                        "query": "Compare which requirement was removed in relay-v1.pdf and relay-v2.pdf.",
                        "compare_revision_ids": [earlier, later],
                    }).json()["comparison"]
                    self.assertEqual(distinct["status"], "complete")
                    self.assertIsNone(distinct["finding"])

                    gap = client.post("/query", json={
                        "query": f"{question} What is the extension requirement?",
                        "compare_revision_ids": [earlier, later],
                    }).json()
                    self.assertEqual(gap["comparison"]["status"], "partial")
                    self.assertIsNone(gap["comparison"]["finding"])
                    for side in gap["comparison"]["sides"]:
                        self.assertTrue(side["claims"])
                        self.assertEqual(side["missing_facts"], ["Extension requirement"])
                    self.assertIn("Still unverified: Extension requirement.", gap["answer"])
                    self.assertEqual(gap["confidence"], 0)

                    partial = client.post("/query", json={"query": question, "compare_revision_ids": [earlier, hours]})
                    self.assertEqual(partial.status_code, 200, partial.text)
                    body = partial.json()
                    self.assertEqual(body["comparison"]["status"], "partial")
                    self.assertIn("relay-v3.pdf", body["answer"])
                    self.assertEqual(body["comparison"]["sides"][1]["claims"], [])
                    self.assertIsNone(body["comparison"]["finding"])
                    self.assertEqual(len(body["source_context"]), 1)
                    if settings.max_retries:
                        self.assertEqual(body["retries_used"], 1)
                        verification = json.loads(model.invoke.call_args.args[0][1].content)
                        retry_candidates = [item for item in verification["quotations"] if item["revision_id"] != earlier]
                        self.assertTrue(retry_candidates)
                        self.assertLessEqual(len(retry_candidates), 3)
                        self.assertEqual({item["revision_id"] for item in retry_candidates}, {hours})

                    calls = model.invoke.call_count
                    missing = client.post("/query", json={"query": question, "compare_revision_ids": [earlier, "missing"]})
                    self.assertEqual(missing.json()["comparison"]["status"], "clarification_required")
                    self.assertEqual(model.invoke.call_count, calls)

                    for minutes in (15, 45):
                        upload = client.post("/upload", files={"file": ("relay-copy.pdf", manual(minutes, "minutes"))})
                        self.assertEqual(upload.status_code, 200, upload.text)
                    ambiguous = client.post("/query", json={"query": "Compare versions of relay-copy.pdf."})
                    options = ambiguous.json()["comparison"]
                    self.assertEqual(options["status"], "clarification_required")
                    self.assertEqual(len(options["choices"]), 2)
                    self.assertEqual(model.invoke.call_count, calls)
                    ids = [choice["revision_id"] for choice in options["choices"]]
                    clarified = client.post("/query", json={
                        "query": f"Compare the deadline in revisions {ids[0][:8]} and {ids[1][:8]}.",
                    })
                    self.assertEqual(clarified.json()["comparison"]["status"], "complete")
                    self.assertEqual([side["revision_id"] for side in clarified.json()["comparison"]["sides"]], ids)

                    upload = client.post("/upload", files={"file": ("relay-equivalent.pdf", manual(1, "hour"))})
                    self.assertEqual(upload.status_code, 200, upload.text)
                    equal = client.post("/query", json={
                        "query": "Compare the deadline in relay-v1.pdf and relay-equivalent.pdf.",
                    })
                    self.assertEqual(equal.status_code, 200, equal.text)
                    finding = equal.json()["comparison"]["finding"]
                    self.assertEqual(finding["kind"], "unchanged")
                    self.assertEqual(finding["values"], ["60 minutes", "1 hour"])

                    first_selection = True

                    def miss_once(messages, **kwargs):
                        nonlocal first_selection
                        payload = json.loads(messages[1].content)
                        if first_selection and "revisions" in payload:
                            first_selection = False
                            payload["revisions"] = [item for item in payload["revisions"] if item["revision_id"] == earlier]
                            messages[1].content = json.dumps(payload)
                        return respond(messages, **kwargs)

                    if settings.max_retries:
                        model.invoke.side_effect = miss_once
                        calls = model.invoke.call_count
                        retried = client.post("/query", json={"query": question}).json()
                        self.assertEqual(retried["retries_used"], 1)
                        self.assertEqual(retried["comparison"]["status"], "complete")
                        self.assertEqual(retried["comparison"]["finding"]["values"], ["60 minutes", "30 minutes"])
                        self.assertEqual(model.invoke.call_count, calls + 3)

                    payment_error = RuntimeError("Payment required")
                    payment_error.status_code = 402
                    model.invoke.side_effect = payment_error
                    calls = model.invoke.call_count
                    denied = client.post("/query", json={"query": question}).json()
                    self.assertEqual(denied["comparison"]["status"], "insufficient_evidence")
                    self.assertEqual(denied["retries_used"], 0)
                    self.assertEqual(model.invoke.call_count, calls + 1)
            finally:
                get_vector_store.cache_clear()
                get_ingestion_service.cache_clear()
                get_workflow.cache_clear()
                get_tracker.cache_clear()
