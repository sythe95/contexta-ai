import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openrouter_api_key: str = ""
    llm_model: str = "openrouter/auto"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    max_tokens: int = 2048
    model_connections_enabled: bool = True
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model_path: str = "/models/ms-marco-MiniLM-L6-v2"

    ssl_verify: bool = True
    ssl_ca_bundle: str = ""

    vector_db_dir: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    tracking_db_path: str = "./data/tracking.db"

    chunk_size: int = 4000
    chunk_overlap: int = 600
    
    # --- UPDATED SETTINGS ---
    top_k: int = 25  # Increased from 20 to cast a wider net for hybrid search
    max_retries: int = 1
    min_confidence: float = 0.45  # Lowered from 0.55 to prevent over-rejection loop

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
