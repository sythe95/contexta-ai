from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError
from pydantic import ValidationError

from app.core.config import get_settings
from app.services.model_connections import (
    ConnectionInput, activate_connection, connection_from_input, connections_db,
    is_loopback, public_settings, save_connection,
)
from app.services.rag import _answer_text, build_connection_model


def require_local_client(request: Request, response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    if not request.client or not is_loopback(request.client.host) or not is_loopback(request.url.hostname):
        raise HTTPException(403, "Open Model Connections from this computer.")
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower():
        raise HTTPException(403, "Open Model Connections from the app.")


router = APIRouter(prefix="/api/model-connections", dependencies=[Depends(require_local_client)])


def require_enabled() -> None:
    if not get_settings().model_connections_enabled:
        raise HTTPException(403, "Model connections are unavailable in demo mode.")


def _read_connection(payload: dict, db):
    try:
        form = ConnectionInput.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(422, "Enter a model ID and check the connection fields.") from exc
    try:
        return connection_from_input(form, db)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("")
def list_model_connections():
    if not get_settings().model_connections_enabled:
        return {"enabled": False}
    with connections_db() as db:
        return public_settings(db)


@router.post("/test", dependencies=[Depends(require_enabled)])
def test_model_connection(payload: dict):
    with connections_db() as db:
        connection = _read_connection(payload, db)
    settings = get_settings()
    try:
        with httpx.Client(verify=settings.ssl_ca_bundle or True, timeout=30.0) as client:
            model = build_connection_model(connection, client, settings, max_retries=0)
            message = model.invoke("Reply with the word OK.")
            if not _answer_text(message).strip():
                raise HTTPException(502, "The model replied without usable text. Try a different model ID.")
    except APITimeoutError as exc:
        raise HTTPException(504, "The provider took too long to respond.") from exc
    except APIConnectionError as exc:
        raise HTTPException(502, "Could not reach the provider. Check the base URL and server.") from exc
    except APIStatusError as exc:
        messages = {
            400: "The provider rejected the chat request. Check that the model supports Chat Completions.",
            401: "The provider rejected the API key.",
            402: "The provider requires credits or billing.",
            403: "The provider denied access to this model.",
            404: "The provider could not find the model or Chat Completions endpoint.",
            429: "The provider rate limit was reached.",
        }
        detail = messages.get(exc.status_code, f"The provider returned HTTP {exc.status_code}.")
        raise HTTPException(502, detail) from exc
    except (APIError, TypeError, ValueError, KeyError, AttributeError) as exc:
        raise HTTPException(502, "The endpoint did not return a compatible chat response.") from exc
    return {"message": "The model returned a text reply."}


@router.post("", dependencies=[Depends(require_enabled)])
def put_model_connection(payload: dict):
    with connections_db() as db:
        db.execute("BEGIN IMMEDIATE")
        save_connection(db, _read_connection(payload, db))
        return public_settings(db)


@router.put("/active/{connection_id}", dependencies=[Depends(require_enabled)])
def select_model_connection(connection_id: str):
    with connections_db() as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            activate_connection(db, connection_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        return public_settings(db)


@router.delete("/{connection_id}", dependencies=[Depends(require_enabled)])
def remove_model_connection(connection_id: str):
    with connections_db() as db:
        if not db.execute("DELETE FROM model_connections WHERE id = ?", (connection_id,)).rowcount:
            raise HTTPException(404, "The saved connection no longer exists.")
        return public_settings(db)
