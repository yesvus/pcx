"""Core domain models for PCX."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class Sensitivity(StrEnum):
    PUBLIC = "public"
    PRIVATE = "private"
    RESTRICTED = "restricted"


class NoteStatus(StrEnum):
    ACTIVE = "active"
    DRAFT = "draft"
    ARCHIVED = "archived"


class SearchMode(StrEnum):
    HYBRID = "hybrid"
    BM25 = "bm25"
    VECTOR = "vector"


class SectionOp(StrEnum):
    REPLACE = "replace"
    APPEND = "append"
    PREPEND = "prepend"


class PolicyContext(BaseModel):
    """Caller identity and sensitivity authorization scope."""

    client_id: str = "default"
    allow_restricted: bool = False
    allow_write: bool = True


class NoteMetadata(BaseModel):
    """Standard YAML frontmatter fields (extra fields preserved)."""

    model_config = {"extra": "allow"}

    type: str = "note"
    created: str | None = None
    updated: str | None = None
    status: str = NoteStatus.ACTIVE.value
    sensitivity: Sensitivity = Sensitivity.PRIVATE
    tags: list[str] = Field(default_factory=list)

    def to_frontmatter_dict(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        if isinstance(data.get("sensitivity"), Sensitivity):
            data["sensitivity"] = data["sensitivity"].value
        if not data.get("tags"):
            data.pop("tags", None)
        return data


class LinkRef(BaseModel):
    """Extracted wikilink or markdown link."""

    target: str
    link_type: Literal["wikilink", "markdown"] = "wikilink"


class DocumentChunk(BaseModel):
    """A heading-aware chunk of a Markdown document."""

    chunk_index: int
    heading_path: str
    content: str
    embedding: list[float] | None = None


class Note(BaseModel):
    """Full representation of a Markdown note."""

    id: UUID | None = None
    path: str
    title: str
    metadata: NoteMetadata = Field(default_factory=NoteMetadata)
    body: str
    raw_markdown: str = ""
    content_hash: str = ""
    tags: list[str] = Field(default_factory=list)
    links: list[LinkRef] = Field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class NoteSummary(BaseModel):
    """Lightweight note listing item."""

    path: str
    title: str
    type: str
    status: str
    sensitivity: Sensitivity
    tags: list[str] = Field(default_factory=list)
    updated: str | None = None


class SearchFilters(BaseModel):
    """Optional filters for note search."""

    prefix: str | None = None
    type: str | None = None
    status: str | None = None
    tag: str | None = None
    include_restricted: bool = False


class SearchResult(BaseModel):
    """A single chunk-level search hit."""

    path: str
    title: str
    heading_path: str
    snippet: str
    score: float
    sensitivity: Sensitivity
    tags: list[str] = Field(default_factory=list)
    bm25_rank: int | None = None
    vector_rank: int | None = None


class RelatedNote(BaseModel):
    """A note related via outgoing link or backlink."""

    path: str
    title: str
    direction: Literal["outgoing", "incoming"]
    depth: int = 1
