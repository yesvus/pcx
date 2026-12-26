"""In-memory document store for tests and small local workflows."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Literal

from pcx.models import (
    DocumentChunk,
    Note,
    NoteSummary,
    RelatedNote,
    SearchFilters,
    SearchMode,
    SearchResult,
    Sensitivity,
)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_RE.findall(text)]


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    denom = math.sqrt(sum(x * x for x in left) * sum(y * y for y in right))
    return sum(x * y for x, y in zip(left, right, strict=True)) / denom if denom else 0.0


class InMemoryDocumentStore:
    def __init__(self) -> None:
        self._notes: dict[str, Note] = {}
        self._chunks: dict[str, list[DocumentChunk]] = {}

    def init_schema(self) -> None:
        return None

    def get_note(self, path: str) -> Note | None:
        note = self._notes.get(path)
        return note.model_copy(deep=True) if note else None

    def upsert_note(self, note: Note, chunks: list[DocumentChunk]) -> Note:
        saved = note.model_copy(deep=True)
        if saved.id is None:
            from uuid import uuid4

            saved.id = uuid4()
        self._notes[saved.path] = saved
        self._chunks[saved.path] = [chunk.model_copy(deep=True) for chunk in chunks]
        return saved.model_copy(deep=True)

    def _allowed(self, note: Note, filters: SearchFilters) -> bool:
        return not (
            (note.metadata.sensitivity == Sensitivity.RESTRICTED and not filters.include_restricted)
            or (filters.prefix and not note.path.startswith(filters.prefix))
            or (filters.type and note.metadata.type != filters.type)
            or (filters.status and note.metadata.status != filters.status)
            or (filters.tag and filters.tag not in (note.tags or note.metadata.tags))
        )

    def list_notes(
        self,
        *,
        prefix: str | None = None,
        note_type: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        include_restricted: bool = False,
    ) -> list[NoteSummary]:
        filters = SearchFilters(
            prefix=prefix,
            type=note_type,
            status=status,
            tag=tag,
            include_restricted=include_restricted,
        )
        result = []
        for note in sorted(self._notes.values(), key=lambda item: item.path.casefold()):
            if self._allowed(note, filters):
                result.append(
                    NoteSummary(
                        path=note.path,
                        title=note.title,
                        type=note.metadata.type,
                        status=note.metadata.status,
                        sensitivity=note.metadata.sensitivity,
                        tags=note.tags or note.metadata.tags,
                        updated=note.metadata.updated,
                    )
                )
        return result

    def search(
        self,
        *,
        query: str,
        query_embedding: list[float] | None,
        mode: SearchMode,
        filters: SearchFilters,
        top_k: int = 10,
    ) -> list[SearchResult]:
        qtokens = _tokens(query)
        candidate_rows: list[tuple[Note, DocumentChunk, float, float]] = []
        for path, chunks in self._chunks.items():
            note = self._notes[path]
            if not self._allowed(note, filters):
                continue
            for chunk in chunks:
                counts = Counter(_tokens(f"{chunk.heading_path} {chunk.content}"))
                bm25 = sum(counts[token] / (counts[token] + 1.2) for token in qtokens)
                vector = (
                    _cosine(query_embedding, chunk.embedding)
                    if query_embedding is not None and chunk.embedding
                    else 0.0
                )
                candidate_rows.append((note, chunk, bm25, vector))
        bm25_rows = sorted(
            (row for row in candidate_rows if row[2] > 0),
            key=lambda row: (-row[2], row[0].path, row[1].chunk_index),
        )
        vector_rows = sorted(
            (row for row in candidate_rows if query_embedding is not None and row[3] > 0),
            key=lambda row: (-row[3], row[0].path, row[1].chunk_index),
        )
        branks = {(row[0].path, row[1].chunk_index): rank for rank, row in enumerate(bm25_rows, 1)}
        vranks = {
            (row[0].path, row[1].chunk_index): rank for rank, row in enumerate(vector_rows, 1)
        }
        results: list[SearchResult] = []
        for note, chunk, bm25, vector in candidate_rows:
            key = (note.path, chunk.chunk_index)
            brank, vrank = branks.get(key), vranks.get(key)
            if mode == SearchMode.BM25:
                score = bm25
            elif mode == SearchMode.VECTOR:
                score = vector
            else:
                score = (1 / (60 + brank) if brank else 0) + (1 / (60 + vrank) if vrank else 0)
            if score > 0:
                results.append(
                    SearchResult(
                        path=note.path,
                        title=note.title,
                        heading_path=chunk.heading_path,
                        snippet=chunk.content[:300],
                        score=score,
                        sensitivity=note.metadata.sensitivity,
                        tags=note.tags or note.metadata.tags,
                        bm25_rank=brank if mode == SearchMode.HYBRID else None,
                        vector_rank=vrank if mode == SearchMode.HYBRID else None,
                    )
                )
        return sorted(results, key=lambda item: (-item.score, item.path, item.heading_path))[
            : max(0, top_k)
        ]

    @staticmethod
    def _target_matches(target: str, candidate: Note) -> bool:
        value = target.strip().casefold().removesuffix(".md")
        path = candidate.path.casefold()
        return value in {
            path,
            path.removesuffix(".md"),
            path.rsplit("/", 1)[-1].removesuffix(".md"),
            candidate.title.casefold(),
        }

    def get_related(
        self, path: str, *, depth: int = 1, include_restricted: bool = False
    ) -> list[RelatedNote]:
        start = self._notes.get(path)
        if start is None:
            return []
        depth = min(3, max(1, depth))
        visited = {path}
        frontier = [(start, 0)]
        found: dict[tuple[str, str], RelatedNote] = {}
        while frontier:
            note, distance = frontier.pop(0)
            if distance >= depth:
                continue
            outgoing: list[Note] = []
            incoming: list[Note] = []
            for candidate in self._notes.values():
                if candidate.path == note.path:
                    continue
                if any(
                    link.link_type == "wikilink" and self._target_matches(link.target, candidate)
                    for link in note.links
                ):
                    outgoing.append(candidate)
                if any(
                    link.link_type == "wikilink" and self._target_matches(link.target, note)
                    for link in candidate.links
                ):
                    incoming.append(candidate)
            direction_groups: tuple[tuple[Literal["outgoing", "incoming"], list[Note]], ...] = (
                ("outgoing", outgoing),
                ("incoming", incoming),
            )
            for direction, group in direction_groups:
                for related in group:
                    if related.path == path:
                        continue
                    if (
                        related.metadata.sensitivity == Sensitivity.RESTRICTED
                        and not include_restricted
                    ):
                        continue
                    next_depth = distance + 1
                    found.setdefault(
                        (related.path, direction),
                        RelatedNote(
                            path=related.path,
                            title=related.title,
                            direction=direction,
                            depth=next_depth,
                        ),
                    )
                    if related.path not in visited:
                        visited.add(related.path)
                        frontier.append((related, next_depth))
        return sorted(
            found.values(), key=lambda item: (item.depth, item.path.casefold(), item.direction)
        )
