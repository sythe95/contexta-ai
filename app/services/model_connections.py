from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from ipaddress import ip_address
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from app.core.config import get_settings


@dataclass(frozen=True)
class Provider:
    label: str
    base_url: str
    model_example: str
    legacy_token_limit: bool = False


PROVIDERS = {
    "openrouter": Provider("OpenRouter", "https://openrouter.ai/api/v1", "openai/gpt-oss-20b"),
    "nvidia": Provider("NVIDIA", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
    "openai": Provider("OpenAI", "https://api.openai.com/v1", "gpt-4.1-mini"),
    "google": Provider("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash", True),
    "groq": Provider("Groq", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"),
    "ollama": Provider("Ollama", "http://127.0.0.1:11434/v1", "qwen3:8b", True),
    "custom": Provider("Custom OpenAI-compatible", "", "Enter the server's model ID", True),
}
DEFAULT_CONNECTION = "default"


@dataclass(frozen=True)
class ModelConnection:
    id: str
    provider: str
    model: str
    base_url: str
    api_key: str = field(repr=False)

    def public(self) -> dict:
        return {
            "id": self.id, "provider": self.provider, "model": self.model,
            "base_url": self.base_url, "has_api_key": bool(self.api_key),
        }


class ConnectionInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    id: str | None = Field(default=None, max_length=32)
    provider: str
    model: str = Field(min_length=1, max_length=250)
    base_url: str = Field(default="", max_length=500)
    api_key: SecretStr | None = Field(default=None, max_length=4096)


def is_loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host or "").is_loopback
    except ValueError:
        return False


def _endpoint(value: str) -> str:
    value = value.rstrip("/")
    try:
        url = urlsplit(value)
        valid_port = url.port is None or url.port > 0
    except ValueError as exc:
        raise ValueError("Enter a valid base URL.") from exc
    if (
        not url.hostname or not valid_port or url.username is not None
        or url.query or url.fragment or any(char.isspace() or char in "\\?#" for char in value)
        or url.path.endswith("/chat/completions")
    ):
        raise ValueError("Enter the base URL, without /chat/completions, credentials, or query parameters.")
    if url.scheme != "https" and (url.scheme != "http" or not is_loopback(url.hostname)):
        raise ValueError("Use HTTPS or an HTTP address on this computer.")
    return value


def connection_from_input(payload: ConnectionInput, db: sqlite3.Connection) -> ModelConnection:
    provider = PROVIDERS.get(payload.provider)
    if not provider:
        raise ValueError("Choose a supported provider.")
    base_url = _endpoint(payload.base_url if payload.provider == "custom" else provider.base_url)
    api_key = payload.api_key.get_secret_value().strip() if payload.api_key else ""
    if payload.id:
        previous = find_connection(db, payload.id)
        if previous is None:
            raise LookupError("The saved connection no longer exists.")
        if previous.provider == payload.provider and previous.base_url == base_url:
            api_key = api_key or previous.api_key
    if not api_key and payload.provider != "ollama" and not is_loopback(urlsplit(base_url).hostname):
        raise ValueError("Enter an API key for this provider.")
    if "\r" in api_key or "\n" in api_key:
        raise ValueError("Enter the API key on one line.")
    return ModelConnection(payload.id or uuid4().hex, payload.provider, payload.model, base_url, api_key)


def _database_path() -> Path:
    return Path(get_settings().tracking_db_path).with_name("model-connections.sqlite3")


@contextmanager
def connections_db():
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS model_connections (
                    id TEXT PRIMARY KEY, provider TEXT NOT NULL, model TEXT NOT NULL,
                    base_url TEXT NOT NULL, api_key TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0
                )
            """)
            yield db
    finally:
        db.close()


def find_connection(db: sqlite3.Connection, connection_id: str) -> ModelConnection | None:
    row = db.execute(
        "SELECT id, provider, model, base_url, api_key FROM model_connections WHERE id = ?",
        (connection_id,),
    ).fetchone()
    return ModelConnection(**row) if row is not None else None


def get_active_connection() -> ModelConnection | None:
    if not get_settings().model_connections_enabled or not _database_path().exists():
        return None
    with connections_db() as db:
        row = db.execute(
            "SELECT id, provider, model, base_url, api_key FROM model_connections WHERE active = 1"
        ).fetchone()
        return ModelConnection(**row) if row is not None else None


def public_settings(db: sqlite3.Connection) -> dict:
    settings = get_settings()
    rows = db.execute("SELECT * FROM model_connections ORDER BY rowid").fetchall()
    return {
        "enabled": True,
        "providers": [{"id": key, **asdict(provider)} for key, provider in PROVIDERS.items()],
        "active_id": next((row["id"] for row in rows if row["active"]), DEFAULT_CONNECTION),
        "default": {
            "id": DEFAULT_CONNECTION,
            "provider": "server",
            "model": settings.llm_model,
            "has_api_key": bool(settings.openrouter_api_key),
        },
        "connections": [
            ModelConnection(row["id"], row["provider"], row["model"], row["base_url"], row["api_key"]).public()
            for row in rows
        ],
    }


def activate_connection(db: sqlite3.Connection, connection_id: str) -> None:
    if connection_id != DEFAULT_CONNECTION and find_connection(db, connection_id) is None:
        raise LookupError("The saved connection no longer exists.")
    db.execute("UPDATE model_connections SET active = (id = ?)", (connection_id,))


def save_connection(db: sqlite3.Connection, connection: ModelConnection) -> None:
    db.execute(
        """
        INSERT INTO model_connections (id, provider, model, base_url, api_key)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET provider = excluded.provider, model = excluded.model,
            base_url = excluded.base_url, api_key = excluded.api_key
        """,
        (connection.id, connection.provider, connection.model, connection.base_url, connection.api_key),
    )
    activate_connection(db, connection.id)
