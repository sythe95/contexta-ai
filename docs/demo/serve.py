"""Serve the inspection-manual demo with deterministic model responses."""

import json
import os
import re
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import uvicorn
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.services.rag import RAGService


DEADLINE = re.compile(r"Return the inspection form within (\d+ days)\.")


def demo_reply(prompt, **_kwargs):
    if isinstance(prompt, str):
        text = "[]" if "Structural Navigator" in prompt else "An inspection procedure."
        return AIMessage(content=text)
    if hasattr(prompt, "to_messages"):
        return AIMessage(content="Use Compare revisions for the inspection-manual demo.")

    request = json.loads(prompt[1].content)
    if "quotations" not in request:
        excerpt_ids = [
            excerpt_id
            for revision in request["revisions"]
            for excerpt_id, quote in revision["excerpts"]
            if DEADLINE.search(quote)
        ]
        return AIMessage(content=json.dumps({"excerpt_ids": excerpt_ids}))

    accepted = []
    coverage = []
    for revision in request["revisions"]:
        evidence_id = None
        for candidate in request["quotations"]:
            if candidate["revision_id"] != revision["revision_id"]:
                continue
            match = DEADLINE.search(candidate["quote"])
            if match:
                evidence_id = candidate["id"]
                accepted.append({
                    "id": evidence_id,
                    "support": match[0],
                    "property_anchor": "Return the inspection form within",
                    "value": match[1],
                })
                break
        facts = [{"fact": "Inspection deadline", "id": evidence_id}]
        if "extension" in request["original_question"].lower():
            facts.append({"fact": "Extension requirement", "id": None})
        coverage.append({"side": revision["side"], "facts": facts})
    return AIMessage(content=json.dumps({
        "accepted": accepted,
        "coverage": coverage,
        "assessment": "changed",
    }))


def main():
    Path("data").mkdir(exist_ok=True)
    data = Path(mkdtemp(prefix="demo-", dir="data"))
    settings = {
        "VECTOR_DB_DIR": str(data / "chroma"),
        "UPLOAD_DIR": str(data / "uploads"),
        "TRACKING_DB_PATH": str(data / "tracking.db"),
        "MODEL_CONNECTIONS_ENABLED": "false",
    }
    with patch.dict(os.environ, settings), patch.object(
        RAGService, "_build_llm", return_value=RunnableLambda(demo_reply)
    ):
        uvicorn.run("app.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
