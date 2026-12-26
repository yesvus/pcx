"""Shared protocols for storage and embeddings so backends remain pluggable."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pcx.models import (
    DocumentChunk,
    Note,
    NoteSummary,
    RelatedNote,
    SearchFilters,
    SearchMode,
    SearchResult,
)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Generates dense vector embeddings for documents and queries."""

    @property
    def dimensions(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


@runtime_checkable
class DocumentStore(Protocol):
    """Storage and retrieval contract (CNPG/Postgres, InMemory, or future Git-backed)."""

    def init_schema(self) -> None: ...

    def get_note(self, path: str) -> Note | None: ...

    def upsert_note(self, note: Note, chunks: list[DocumentChunk]) -> Note: ...

    def list_notes(
        self,
        *,
        prefix: str | None = None,
        note_type: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        include_restricted: bool = False,
    ) -> list[NoteSummary]: ...

    def search(
        self,
        *,
        query: str,
        query_embedding: list[float] | None,
        mode: SearchMode,
        filters: SearchFilters,
        top_k: int = 10,
    ) -> list[SearchResult]: ...

    def get_related(
        self,
        path: str,
        *,
        depth: int = 1,
        include_restricted: bool = False,
    ) -> list[RelatedNote]: ...


@runtime_checkable
class Reranker(Protocol):
    """Optional second-stage reranker for search results."""

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]: ...
