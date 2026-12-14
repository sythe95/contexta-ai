from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.api.model_connections import router
from app.api.routes import get_workflow
from app.core.config import get_settings
from app.services.model_connections import ModelConnection, get_active_connection
from app.services.rag import build_connection_model


class ModelConnectionsTest(TestCase):
    prefix = "/api/model-connections"

    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        temporary = resources.enter_context(TemporaryDirectory())
        self.settings = get_settings()
        resources.enter_context(patch.object(self.settings, "tracking_db_path", str(Path(temporary) / "tracking.db")))
        resources.enter_context(patch.object(self.settings, "model_connections_enabled", True))
        self.addCleanup(get_workflow.cache_clear)
        app = FastAPI()
        app.include_router(router)
        self.client = resources.enter_context(
            TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
        )

    def save(self, **payload):
        result = self.client.post(self.prefix, json=payload)
        self.assertEqual(result.status_code, 200, result.text)
        return result

    def test_profiles_switch_model_without_crossing_credentials(self):
        first = self.save(provider="nvidia", model="model-a", api_key="provider-a-secret")
        first_id = first.json()["active_id"]
        active = get_active_connection()
        self.assertEqual(active.api_key, "provider-a-secret")
        with patch("app.services.rag.RAGService._build_llm", return_value=RunnableLambda(str)):
            first_workflow = get_workflow(active)
            second = self.save(provider="ollama", model="model-b")
            second_id = second.json()["active_id"]
            self.assertNotEqual(first_id, second_id)
            self.assertNotIn("provider-a-secret", self.client.get(self.prefix).text)
            self.assertEqual(self.client.get(self.prefix).json()["active_id"], second_id)
            second_workflow = get_workflow(get_active_connection())
            self.assertEqual(second_workflow.rag.connection.model, "model-b")
            self.assertEqual(second_workflow.rag.connection.api_key, "")
            self.assertEqual(first_workflow.rag.connection.model, "model-a")
            self.assertEqual(first_workflow.rag.connection.api_key, "provider-a-secret")
        self.assertEqual(self.client.delete(f"{self.prefix}/{second_id}").json()["active_id"], "default")
        self.assertIsNone(get_active_connection())
        self.assertEqual(self.client.put(f"{self.prefix}/active/{first_id}").status_code, 200)
        self.assertEqual(get_active_connection().provider, "nvidia")

    def test_edit_key_reuse_requires_the_same_endpoint(self):
        original = self.save(
            provider="custom", base_url="https://provider.example/v1", model="one", api_key="keep-secret",
        )
        connection_id = original.json()["active_id"]
        self.save(id=connection_id, provider="custom", base_url="https://provider.example/v1/", model="two")
        self.assertEqual(get_active_connection().api_key, "keep-secret")
        response = self.client.post(self.prefix, json={
            "id": connection_id, "provider": "custom", "base_url": "https://another.example/v1",
            "model": "three",
        })
        self.assertEqual(response.status_code, 422)
        self.assertEqual(get_active_connection().model, "two")

    def test_custom_url_and_local_access_validation(self):
        for url in (
            "http://external.example/v1", "https://person:secret@example.com/v1",
            "https://example.com/v1?key=secret", "http://127.0.0.1:11434/v1/chat/completions",
        ):
            with self.subTest(url=url):
                response = self.client.post(self.prefix + "/test", json={
                    "provider": "custom", "base_url": url, "model": "demo",
                })
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("secret", response.text)
        self.assertEqual(self.client.get(self.prefix, headers={"Host": "external.example"}).status_code, 403)
        self.assertEqual(self.client.post(
            self.prefix, headers={"Origin": "https://external.example"}, json={},
        ).status_code, 403)
        self.assertIsNone(get_active_connection())

    def test_models_use_the_right_token_field_and_endpoint(self):
        for provider, expected_field in (("ollama", "max_tokens"), ("openai", "max_completion_tokens")):
            with self.subTest(provider=provider):
                connection = ModelConnection("one", provider, "example", "https://test.example/v1", "test-key")

                def reply(request):
                    self.assertEqual(request.url.path, "/v1/chat/completions")
                    self.assertEqual(request.headers["authorization"], "Bearer test-key")
                    body = json.loads(request.content)
                    self.assertEqual(body["model"], "example")
                    self.assertEqual(body[expected_field], self.settings.max_tokens)
                    self.assertNotIn("temperature", body)
                    return httpx.Response(200, json={
                        "model": "example",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                    })

                with httpx.Client(transport=httpx.MockTransport(reply)) as client:
                    self.assertEqual(build_connection_model(connection, client, self.settings).invoke("Test").content, "OK")
