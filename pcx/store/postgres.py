"""PostgreSQL document store using psycopg 3 and pgvector."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import psycopg
from pgvector.psycopg import register_vector

from pcx.models import (
    DocumentChunk,
    LinkRef,
    Note,
    NoteMetadata,
    NoteSummary,
    RelatedNote,
    SearchFilters,
    SearchMode,
    SearchResult,
    Sensitivity,
)

_TSQUERY_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        # English
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "what",
        "when", "where", "which", "who", "why", "with",
        # Turkish
        "ama", "bir", "bu", "da", "de", "en", "gibi", "hem", "ile", "için",
        "ki", "mi", "mı", "mu", "mü", "ne", "nasıl", "ve", "veya", "ya",
    }
)


def _build_or_tsquery(query: str) -> str:
    """Build a safe OR-joined Postgres tsquery string from Unicode word tokens."""
    seen: set[str] = set()
    tokens: list[str] = []
    for raw in _TSQUERY_TOKEN_RE.findall(query.casefold()):
        if len(raw) < 2 or raw in _STOPWORDS or raw in seen:
            continue
        seen.add(raw)
        tokens.append(raw)
    if not tokens:
        tokens = [t for t in _TSQUERY_TOKEN_RE.findall(query.casefold()) if t]
    return " | ".join(tokens)


class PostgresDocumentStore:
    def __init__(self, database_url: str, embedding_dimensions: int = 384) -> None:
        self.database_url = database_url
        self.embedding_dimensions = embedding_dimensions

    def _connect(self) -> psycopg.Connection[Any]:
        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def init_schema(self) -> None:
        schema = (
            (Path(__file__).with_name("schema.sql"))
            .read_text()
            .replace("{dimensions}", str(self.embedding_dimensions))
        )
        with psycopg.connect(self.database_url) as conn:
            conn.execute(schema)

    @staticmethod
    def _note(row: Any, links: list[LinkRef] | None = None) -> Note:
        frontmatter = row[7] or {}
        metadata = NoteMetadata.model_validate(
            frontmatter | {"type": row[3], "status": row[4], "sensitivity": row[5], "tags": row[6]}
        )
        return Note(
            id=row[0],
            path=row[1],
            title=row[2],
            metadata=metadata,
            body=row[8],
            raw_markdown=row[9],
            content_hash=row[10],
            tags=row[6],
            links=links or [],
            created_at=row[11],
            updated_at=row[12],
        )

    def get_note(self, path: str) -> Note | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id,path,title,doc_type,status,sensitivity,tags,frontmatter,body_md,raw_markdown,content_hash,created_at,updated_at FROM documents WHERE path=%s",  # noqa: E501
                (path,),
            ).fetchone()
            if row is None:
                return None
            links = conn.execute(
                "SELECT target,link_type FROM document_links WHERE source_doc_id=%s", (row[0],)
            ).fetchall()
            return self._note(row, [LinkRef(target=item[0], link_type=item[1]) for item in links])

    def upsert_note(self, note: Note, chunks: list[DocumentChunk]) -> Note:
        note_id = note.id or uuid4()
        frontmatter = note.metadata.to_frontmatter_dict()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents "
                "(id,path,title,doc_type,status,sensitivity,tags,frontmatter,body_md, "
                "raw_markdown,content_hash) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT (path) DO UPDATE SET title=excluded.title,doc_type=excluded.doc_type, "
                "status=excluded.status,sensitivity=excluded.sensitivity,tags=excluded.tags, "
                "frontmatter=excluded.frontmatter,body_md=excluded.body_md, "
                "raw_markdown=excluded.raw_markdown,content_hash=excluded.content_hash, "
                "updated_at=NOW() "
                "RETURNING id,path,title,doc_type,status,sensitivity,tags,frontmatter,body_md, "
                "raw_markdown,content_hash,created_at,updated_at",
                (
                    note_id,
                    note.path,
                    note.title,
                    note.metadata.type,
                    note.metadata.status,
                    note.metadata.sensitivity.value,
                    note.tags or note.metadata.tags,
                    json.dumps(frontmatter),
                    note.body,
                    note.raw_markdown,
                    note.content_hash,
                ),
            )
            row = conn.execute(
                "SELECT id,path,title,doc_type,status,sensitivity,tags,frontmatter,body_md,raw_markdown,content_hash,created_at,updated_at FROM documents WHERE path=%s",  # noqa: E501
                (note.path,),
            ).fetchone()
            if row is None:
                raise RuntimeError(f"Failed to read back upserted note: {note.path}")
            conn.execute("DELETE FROM document_chunks WHERE document_id=%s", (row[0],))
            conn.execute("DELETE FROM document_links WHERE source_doc_id=%s", (row[0],))
            for chunk in chunks:
                conn.execute(
                    "INSERT INTO document_chunks (document_id,chunk_index,heading_path,content,embedding) VALUES (%s,%s,%s,%s,%s)",  # noqa: E501
                    (row[0], chunk.chunk_index, chunk.heading_path, chunk.content, chunk.embedding),
                )
            for link in note.links:
                conn.execute(
                    "INSERT INTO document_links (source_doc_id,target,link_type) VALUES (%s,%s,%s)",
                    (row[0], link.target, link.link_type),
                )
            links = [LinkRef(target=item.target, link_type=item.link_type) for item in note.links]
            return self._note(row, links)

    def list_notes(
        self,
        *,
        prefix: str | None = None,
        note_type: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        include_restricted: bool = False,
    ) -> list[NoteSummary]:
        clauses, params = [], []
        if prefix is not None:
            clauses.append("path LIKE %s")
            params.append(prefix.replace("%", "\\%").replace("_", "\\_") + "%")
        if note_type is not None:
            clauses.append("doc_type=%s")
            params.append(note_type)
        if status is not None:
            clauses.append("status=%s")
            params.append(status)
        if tag is not None:
            clauses.append("%s=ANY(tags)")
            params.append(tag)
        if not include_restricted:
            clauses.append("sensitivity <> 'restricted'")
        sql = (
            "SELECT path,title,doc_type,status,sensitivity,tags,frontmatter FROM documents"
            + (" WHERE " + " AND ".join(clauses) if clauses else "")
            + " ORDER BY path"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            NoteSummary(
                path=r[0],
                title=r[1],
                type=r[2],
                status=r[3],
                sensitivity=r[4],
                tags=r[5],
                updated=(r[6] or {}).get("updated"),
            )
            for r in rows
        ]

    def search(
        self,
        *,
        query: str,
        query_embedding: list[float] | None,
        mode: SearchMode,
        filters: SearchFilters,
        top_k: int = 10,
    ) -> list[SearchResult]:
        clauses = ["(d.sensitivity <> 'restricted' OR %s)"]
        params: list[Any] = [filters.include_restricted]
        if filters.prefix is not None:
            clauses.append("d.path LIKE %s")
            params.append(filters.prefix.replace("%", "\\%").replace("_", "\\_") + "%")
        if filters.type is not None:
            clauses.append("d.doc_type=%s")
            params.append(filters.type)
        if filters.status is not None:
            clauses.append("d.status=%s")
            params.append(filters.status)
        if filters.tag is not None:
            clauses.append("%s=ANY(d.tags)")
            params.append(filters.tag)
        where = " AND ".join(clauses)
        common = (
            "SELECT c.id AS chunk_id,d.path,d.title,c.heading_path,c.content,d.sensitivity,d.tags FROM document_chunks c JOIN documents d ON d.id=c.document_id WHERE "  # noqa: E501
            + where
        )
        ts_query = _build_or_tsquery(query)
        if mode == SearchMode.BM25:
            if not ts_query:
                return []
            sql = (
                "WITH eligible AS ("
                + common
                + ") SELECT e.*, ts_rank_cd(c.tsv,to_tsquery('simple',%s)) score FROM eligible e JOIN document_chunks c ON c.id=e.chunk_id WHERE c.tsv @@ to_tsquery('simple',%s) ORDER BY score DESC LIMIT %s"  # noqa: E501
            )
            args = [*params, ts_query, ts_query, top_k]
        elif mode == SearchMode.VECTOR:
            if query_embedding is None:
                return []
            sql = (
                "WITH eligible AS ("
                + common
                + ") SELECT e.*, 1-(c.embedding <=> %s::vector) score FROM eligible e JOIN document_chunks c ON c.id=e.chunk_id WHERE c.embedding IS NOT NULL ORDER BY c.embedding <=> %s::vector LIMIT %s"  # noqa: E501
            )
            args = [*params, query_embedding, query_embedding, top_k]
        else:
            if query_embedding is None:
                return self.search(
                    query=query,
                    query_embedding=None,
                    mode=SearchMode.BM25,
                    filters=filters,
                    top_k=top_k,
                )
            if not ts_query:
                return self.search(
                    query=query,
                    query_embedding=query_embedding,
                    mode=SearchMode.VECTOR,
                    filters=filters,
                    top_k=top_k,
                )
            sql = (
                "WITH eligible AS (" + common + "), bm AS ("
                "SELECT e.chunk_id,row_number() OVER ("
                "ORDER BY ts_rank_cd(c.tsv,to_tsquery('simple',%s)) DESC) r "
                "FROM eligible e JOIN document_chunks c ON c.id=e.chunk_id "
                "WHERE c.tsv @@ to_tsquery('simple',%s) LIMIT %s), "
                "vec AS (SELECT e.chunk_id,row_number() OVER ("
                "ORDER BY c.embedding <=> %s::vector) r FROM eligible e "
                "JOIN document_chunks c ON c.id=e.chunk_id "
                "WHERE c.embedding IS NOT NULL LIMIT %s), "
                "ranks AS (SELECT coalesce(b.chunk_id,v.chunk_id) chunk_id, "
                "b.r bm25_rank,v.r vector_rank, "
                "coalesce(1.0/(60+b.r),0)+coalesce(1.0/(60+v.r),0) score "
                "FROM bm b FULL OUTER JOIN vec v ON b.chunk_id=v.chunk_id) "
                "SELECT e.*,r.score,r.bm25_rank,r.vector_rank FROM ranks r "
                "JOIN eligible e ON e.chunk_id=r.chunk_id ORDER BY r.score DESC LIMIT %s"
            )
            candidate_limit = max(top_k * 3, 20)
            args = [
                *params,
                ts_query,
                ts_query,
                candidate_limit,
                query_embedding,
                candidate_limit,
                top_k,
            ]
        with self._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        output = []
        for row in rows:
            if mode == SearchMode.HYBRID:
                (
                    chunk_id,
                    path,
                    title,
                    heading,
                    content,
                    sensitivity,
                    tags,
                    score,
                    bm_rank,
                    vec_rank,
                ) = row
            else:
                chunk_id, path, title, heading, content, sensitivity, tags, score = row
                bm_rank = vec_rank = None
            output.append(
                SearchResult(
                    path=path,
                    title=title,
                    heading_path=heading,
                    snippet=content[:300],
                    score=float(score),
                    sensitivity=sensitivity,
                    tags=tags,
                    bm25_rank=bm_rank,
                    vector_rank=vec_rank,
                )
            )
        return output

    def get_related(
        self, path: str, *, depth: int = 1, include_restricted: bool = False
    ) -> list[RelatedNote]:
        depth = min(3, max(1, depth))
        with self._connect() as conn:
            rows = conn.execute("SELECT id,path,title,sensitivity FROM documents").fetchall()
            links = conn.execute(
                "SELECT d.path,l.target,l.link_type FROM document_links l JOIN documents d ON d.id=l.source_doc_id"  # noqa: E501
            ).fetchall()
        by_path = {r[1]: r for r in rows}
        if path not in by_path:
            return []

        def matches(target: str, candidate: Any) -> bool:
            value = target.casefold().removesuffix(".md")
            return value in {
                candidate[1].casefold(),
                candidate[1].casefold().removesuffix(".md"),
                candidate[1].rsplit("/", 1)[-1].casefold().removesuffix(".md"),
                candidate[2].casefold(),
            }

        found: dict[tuple[str, str], RelatedNote] = {}
        visited = {path}
        frontier = [(path, 0)]
        while frontier:
            current, distance = frontier.pop(0)
            if distance >= depth:
                continue
            out = []
            inc = []
            for src, target, kind in links:
                if kind != "wikilink":
                    continue
                if src == current:
                    for candidate in rows:
                        if candidate[1] != current and matches(target, candidate):
                            out.append(candidate)
                elif src != current and matches(target, by_path[current]):
                    inc.append(by_path[src])
            direction_groups: tuple[tuple[Literal["outgoing", "incoming"], list[Any]], ...] = (
                ("outgoing", out),
                ("incoming", inc),
            )
            for direction, items in direction_groups:
                for item in items:
                    if item[3] == Sensitivity.RESTRICTED.value and not include_restricted:
                        continue
                    next_depth = distance + 1
                    found.setdefault(
                        (item[1], direction),
                        RelatedNote(
                            path=item[1], title=item[2], direction=direction, depth=next_depth
                        ),
                    )
                    if item[1] not in visited:
                        visited.add(item[1])
                        frontier.append((item[1], next_depth))
        return sorted(
            found.values(), key=lambda item: (item.depth, item.path.casefold(), item.direction)
        )
