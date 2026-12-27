"""Configuration via environment variables (PCX_*)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PCX_", env_file=".env", extra="ignore")

    # Storage
    store_backend: Literal["postgres", "memory"] = "postgres"
    database_url: str = "postgresql://pcx:pcx@localhost:5432/pcx"

    # Embeddings (default: cluster-local CPU ONNX multilingual model)
    embedding_provider: Literal["fastembed", "openai", "fake"] = "fastembed"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dimensions: int = 384
    embedding_api_base: str | None = None
    embedding_api_key: str | None = None

    # Optional reranker
    reranker_provider: Literal["none", "fastembed"] = "none"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Chunking
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 150

    # Policy
    restricted_prefixes: list[str] = Field(
        default_factory=lambda: ["People/", "Health/", "Finance/"]
    )
    readonly_prefixes: list[str] = Field(default_factory=lambda: ["Archive/"])
    default_timezone: str = "Europe/Istanbul"

    # Server
    host: str = "0.0.0.0"
    port: int = 8080
    transport: Literal["streamable-http", "stdio"] = "streamable-http"
    allow_restricted_default: bool = False

    # Bidirectional vault mirror (local PVC / Syncthing pairing)
    vault_mirror_dir: str | None = None
    vault_sync_interval_seconds: int = 30
    vault_sync_allow_restricted: bool = False
