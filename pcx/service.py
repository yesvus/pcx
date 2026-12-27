"""Transport-agnostic application service for PCX."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pcx.config import Settings
from pcx.embeddings import create_embedding_provider
from pcx.markdown import (
    compute_content_hash,
    parse_note,
    render_markdown,
    today_iso,
)
from pcx.markdown import (
    update_section as md_update_section,
)
from pcx.models import (
    Note,
    NoteMetadata,
    NoteStatus,
    NoteSummary,
    PolicyContext,
    RelatedNote,
    SearchFilters,
    SearchMode,
    SearchResult,
    SectionOp,
    Sensitivity,
)
from pcx.policy import PolicyEnforcer, PolicyError
from pcx.protocols import DocumentStore, EmbeddingProvider, Reranker
from pcx.reranker import NoOpReranker, create_reranker
from pcx.store.memory import InMemoryDocumentStore
from pcx.store.postgres import PostgresDocumentStore

logger = logging.getLogger(__name__)

_INGEST_SKIP_DIRS = frozenset({".git", ".obsidian", ".trash", ".stfolder", ".stversions"})


def _atomic_write_text(dest: Path, content: str) -> None:
    """Write text atomically via a sibling temp file and os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=".pcx-tmp-",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _slugify(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return slug[:60] or "note"


def build_store(settings: Settings) -> DocumentStore:
    """Instantiate the configured DocumentStore backend."""
    if settings.store_backend == "memory":
        return InMemoryDocumentStore()
    return PostgresDocumentStore(
        settings.database_url,
        embedding_dimensions=settings.embedding_dimensions,
    )


class PCXService:
    """Core PKB service enforcing policy, chunking, embeddings, and storage."""

    def __init__(
        self,
        store: DocumentStore,
        embedder: EmbeddingProvider,
        policy: PolicyEnforcer,
        settings: Settings,
        reranker: Reranker | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.policy = policy
        self.settings = settings
        self.reranker = reranker

    def _emit_audit(
        self,
        ctx: PolicyContext,
        tool: str,
        start_time: float,
        *,
        path: str | None = None,
        outcome: str = "ok",
    ) -> None:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        event = self.policy.audit_event(
            ctx,
            tool,
            path=path,
            outcome=outcome,
            latency_ms=latency_ms,
        )
        logger.info(json.dumps(event, sort_keys=True))

    def _mirror_note_to_disk(self, norm_path: str, content: str) -> None:
        mirror_dir = self.settings.vault_mirror_dir
        if not mirror_dir:
            return
        try:
            root = Path(mirror_dir).expanduser().resolve()
            dest = (root / norm_path).resolve()
            if not dest.is_relative_to(root):
                logger.warning("Skipping unsafe mirror path: %s", norm_path)
                return
            _atomic_write_text(dest, content)
        except OSError as exc:
            logger.warning("Failed to mirror %s to %s: %s", norm_path, mirror_dir, exc)

    def _save_note(
        self,
        norm_path: str,
        body: str,
        note_meta: NoteMetadata,
    ) -> Note:
        raw_markdown = render_markdown(note_meta, body)
        note, chunks = parse_note(
            norm_path,
            raw_markdown,
            chunk_max_chars=self.settings.chunk_max_chars,
            chunk_overlap_chars=self.settings.chunk_overlap_chars,
        )
        if chunks:
            embeddings = self.embedder.embed_documents([c.content for c in chunks])
            for chunk, emb in zip(chunks, embeddings, strict=True):
                chunk.embedding = emb
        saved = self.store.upsert_note(note, chunks)
        if self.settings.vault_mirror_dir:
            self._mirror_note_to_disk(norm_path, saved.raw_markdown or raw_markdown)
        return saved

    def _merge_metadata(
        self,
        existing: Note | None,
        metadata: dict[str, Any] | None,
    ) -> NoteMetadata:
        today = today_iso(self.settings.default_timezone)
        base_meta: dict[str, Any] = {}
        if existing is not None:
            base_meta = existing.metadata.model_dump()
        if metadata:
            base_meta.update(metadata)
        if (
            existing is not None
            and existing.metadata.created
            and not (metadata and "created" in metadata)
        ):
            base_meta["created"] = existing.metadata.created
        elif not base_meta.get("created"):
            base_meta["created"] = today
        base_meta["updated"] = today
        return NoteMetadata.model_validate(base_meta)

    def search_notes(
        self,
        ctx: PolicyContext,
        query: str,
        *,
        mode: SearchMode = SearchMode.HYBRID,
        filters: SearchFilters | None = None,
        top_k: int = 10,
    ) -> list[SearchResult]:
        start = time.perf_counter()
        outcome = "ok"
        try:
            effective_filters = filters.model_copy() if filters is not None else SearchFilters()
            effective_filters.include_restricted = self.policy.can_include_restricted(
                ctx, effective_filters.include_restricted
            )
            query_embedding: list[float] | None = None
            if mode in (SearchMode.HYBRID, SearchMode.VECTOR):
                query_embedding = self.embedder.embed_query(query)
            use_reranker = self.reranker is not None and not isinstance(
                self.reranker, NoOpReranker
            )
            fetch_k = max(top_k * 3, 15) if use_reranker else top_k
            results = self.store.search(
                query=query,
                query_embedding=query_embedding,
                mode=mode,
                filters=effective_filters,
                top_k=fetch_k,
            )
            if not effective_filters.include_restricted:
                results = [
                    r
                    for r in results
                    if self.policy.effective_sensitivity(r.path, r.sensitivity)
                    != Sensitivity.RESTRICTED
                ]
            if use_reranker and self.reranker is not None:
                results = self.reranker.rerank(query, results, top_k)
            return results
        except PolicyError:
            outcome = "denied"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "search_notes", start, outcome=outcome)

    def read_note(self, ctx: PolicyContext, path: str) -> dict[str, Any]:
        start = time.perf_counter()
        outcome = "ok"
        norm_path: str | None = None
        try:
            norm_path = self.policy.normalize_path(path)
            note = self.store.get_note(norm_path)
            if note is None:
                raise FileNotFoundError(f"Note not found: {norm_path}")
            eff_sens = self.policy.effective_sensitivity(note.path, note.metadata.sensitivity)
            self.policy.check_read(ctx, note.path, eff_sens)
            related = self.store.get_related(
                note.path,
                depth=1,
                include_restricted=ctx.allow_restricted,
            )
            outgoing = [r.model_dump(mode="json") for r in related if r.direction == "outgoing"]
            incoming = [r.model_dump(mode="json") for r in related if r.direction == "incoming"]
            return {
                "path": note.path,
                "title": note.title,
                "metadata": note.metadata.to_frontmatter_dict(),
                "body": note.body,
                "raw_markdown": note.raw_markdown,
                "content_hash": note.content_hash,
                "tags": note.tags,
                "links": [link.model_dump(mode="json") for link in note.links],
                "outgoing": outgoing,
                "incoming": incoming,
            }
        except PolicyError:
            outcome = "denied"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "read_note", start, path=norm_path, outcome=outcome)

    def list_notes(
        self,
        ctx: PolicyContext,
        *,
        prefix: str | None = None,
        note_type: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        include_restricted: bool = False,
    ) -> list[NoteSummary]:
        start = time.perf_counter()
        outcome = "ok"
        try:
            effective_restricted = self.policy.can_include_restricted(ctx, include_restricted)
            summaries = self.store.list_notes(
                prefix=prefix,
                note_type=note_type,
                status=status,
                tag=tag,
                include_restricted=effective_restricted,
            )
            if not effective_restricted:
                summaries = [
                    s
                    for s in summaries
                    if self.policy.effective_sensitivity(s.path, s.sensitivity)
                    != Sensitivity.RESTRICTED
                ]
            return summaries
        except PolicyError:
            outcome = "denied"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "list_notes", start, outcome=outcome)

    def get_related_notes(
        self,
        ctx: PolicyContext,
        path: str,
        *,
        depth: int = 1,
        include_restricted: bool = False,
    ) -> list[RelatedNote]:
        start = time.perf_counter()
        outcome = "ok"
        norm_path: str | None = None
        try:
            norm_path = self.policy.normalize_path(path)
            note = self.store.get_note(norm_path)
            if note is None:
                raise FileNotFoundError(f"Note not found: {norm_path}")
            eff_sens = self.policy.effective_sensitivity(note.path, note.metadata.sensitivity)
            self.policy.check_read(ctx, note.path, eff_sens)
            effective_restricted = self.policy.can_include_restricted(ctx, include_restricted)
            related = self.store.get_related(
                norm_path,
                depth=depth,
                include_restricted=effective_restricted,
            )
            if not effective_restricted:
                filtered: list[RelatedNote] = []
                for rel in related:
                    rel_note = self.store.get_note(rel.path)
                    if rel_note is None:
                        continue
                    rel_sens = self.policy.effective_sensitivity(
                        rel_note.path, rel_note.metadata.sensitivity
                    )
                    if rel_sens != Sensitivity.RESTRICTED:
                        filtered.append(rel)
                return filtered
            return related
        except PolicyError:
            outcome = "denied"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "get_related_notes", start, path=norm_path, outcome=outcome)

    def upsert_note(
        self,
        ctx: PolicyContext,
        path: str,
        body: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Note:
        start = time.perf_counter()
        outcome = "ok"
        norm_path: str | None = None
        try:
            norm_path = self.policy.normalize_path(path)
            existing = self.store.get_note(norm_path)
            if existing is not None:
                existing_sens = self.policy.effective_sensitivity(
                    norm_path, existing.metadata.sensitivity
                )
                self.policy.check_write(ctx, norm_path, existing_sens)
            note_meta = self._merge_metadata(existing, metadata)
            eff_sens = self.policy.effective_sensitivity(norm_path, note_meta.sensitivity)
            self.policy.check_write(ctx, norm_path, eff_sens)
            return self._save_note(norm_path, body, note_meta)
        except PolicyError:
            outcome = "denied"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "upsert_note", start, path=norm_path, outcome=outcome)

    def append_inbox(
        self,
        ctx: PolicyContext,
        content: str,
        *,
        title: str | None = None,
    ) -> Note:
        start = time.perf_counter()
        outcome = "ok"
        norm_path: str | None = None
        try:
            now = datetime.now(ZoneInfo(self.settings.default_timezone))
            today = now.date().isoformat()
            timestamp = now.strftime("%H:%M")
            raw_path = (
                f"Inbox/{today}-{_slugify(title)}.md" if title else f"Inbox/{today}-inbox.md"
            )
            norm_path = self.policy.normalize_path(raw_path)

            existing = self.store.get_note(norm_path)
            if existing is not None:
                existing_sens = self.policy.effective_sensitivity(
                    norm_path, existing.metadata.sensitivity
                )
                self.policy.check_write(ctx, norm_path, existing_sens)

            inbox_meta = self._merge_metadata(
                existing,
                {
                    "type": "inbox",
                    "status": NoteStatus.ACTIVE.value,
                    "sensitivity": Sensitivity.PRIVATE.value,
                },
            )
            eff_sens = self.policy.effective_sensitivity(norm_path, inbox_meta.sensitivity)
            self.policy.check_write(ctx, norm_path, eff_sens)

            stripped = content.strip()
            if existing is not None:
                base_body = existing.body.rstrip()
                new_body = f"{base_body}\n\n## {timestamp}\n\n{stripped}\n"
            elif title:
                if stripped.startswith("# "):
                    new_body = f"{stripped}\n"
                else:
                    new_body = f"# {title}\n\n{stripped}\n"
            else:
                new_body = f"# Inbox {today}\n\n## {timestamp}\n\n{stripped}\n"

            return self._save_note(norm_path, new_body, inbox_meta)
        except PolicyError:
            outcome = "denied"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "append_inbox", start, path=norm_path, outcome=outcome)

    def update_section(
        self,
        ctx: PolicyContext,
        path: str,
        heading: str,
        content: str,
        *,
        operation: SectionOp = SectionOp.REPLACE,
        create_if_missing: bool = False,
    ) -> Note:
        start = time.perf_counter()
        outcome = "ok"
        norm_path: str | None = None
        try:
            norm_path = self.policy.normalize_path(path)
            existing = self.store.get_note(norm_path)
            if existing is None:
                raise FileNotFoundError(f"Note not found: {norm_path}")
            eff_sens = self.policy.effective_sensitivity(norm_path, existing.metadata.sensitivity)
            self.policy.check_write(ctx, norm_path, eff_sens)

            new_body = md_update_section(
                existing.body,
                heading,
                content,
                operation=operation,
                create_if_missing=create_if_missing,
            )
            note_meta = self._merge_metadata(existing, None)
            return self._save_note(norm_path, new_body, note_meta)
        except PolicyError:
            outcome = "denied"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "update_section", start, path=norm_path, outcome=outcome)

    def ingest_file(
        self,
        ctx: PolicyContext,
        root_dir: Path,
        file_path: Path,
    ) -> Literal["ingested", "skipped"]:
        """Ingest a single Markdown file relative to root_dir into the store."""
        rel_path = file_path.relative_to(root_dir).as_posix()
        norm_path = self.policy.normalize_path(rel_path)
        raw = file_path.read_text(encoding="utf-8")
        content_hash = compute_content_hash(raw)
        existing = self.store.get_note(norm_path)
        if existing is not None and existing.content_hash == content_hash:
            return "skipped"

        note, chunks = parse_note(
            norm_path,
            raw,
            chunk_max_chars=self.settings.chunk_max_chars,
            chunk_overlap_chars=self.settings.chunk_overlap_chars,
        )
        eff_sens = self.policy.effective_sensitivity(norm_path, note.metadata.sensitivity)
        if not ctx.allow_write:
            raise PolicyError("Write access denied for caller context.")
        self.policy.check_read(ctx, norm_path, eff_sens)
        note.metadata.sensitivity = eff_sens

        if chunks:
            embeddings = self.embedder.embed_documents([c.content for c in chunks])
            for chunk, emb in zip(chunks, embeddings, strict=True):
                chunk.embedding = emb
        self.store.upsert_note(note, chunks)
        return "ingested"

    def ingest_directory(self, ctx: PolicyContext, root_dir: Path) -> dict[str, int]:
        start = time.perf_counter()
        outcome = "ok"
        try:
            if not root_dir.exists() or not root_dir.is_dir():
                raise FileNotFoundError(f"Directory not found: {root_dir}")

            ingested = 0
            skipped = 0
            errors = 0

            for file_path in sorted(root_dir.rglob("*.md")):
                rel_parts = file_path.relative_to(root_dir).parts
                if any(part in _INGEST_SKIP_DIRS for part in rel_parts):
                    continue
                rel_path = file_path.relative_to(root_dir).as_posix()
                try:
                    result = self.ingest_file(ctx, root_dir, file_path)
                    if result == "ingested":
                        ingested += 1
                    else:
                        skipped += 1
                except Exception as exc:
                    logger.warning("Failed to ingest %s: %s", rel_path, exc)
                    errors += 1

            return {"ingested": ingested, "skipped": skipped, "errors": errors}
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "ingest_directory", start, path=str(root_dir), outcome=outcome)

    def export_directory(
        self,
        ctx: PolicyContext,
        out_dir: Path,
        *,
        include_restricted: bool = False,
    ) -> int:
        start = time.perf_counter()
        outcome = "ok"
        try:
            effective_restricted = self.policy.can_include_restricted(ctx, include_restricted)
            summaries = self.store.list_notes(include_restricted=effective_restricted)
            resolved_root = out_dir.resolve()
            resolved_root.mkdir(parents=True, exist_ok=True)
            exported = 0

            for summary in summaries:
                note = self.store.get_note(summary.path)
                if note is None:
                    continue
                eff_sens = self.policy.effective_sensitivity(note.path, note.metadata.sensitivity)
                if eff_sens == Sensitivity.RESTRICTED and not effective_restricted:
                    continue
                dest = (resolved_root / note.path).resolve()
                if not dest.is_relative_to(resolved_root):
                    logger.warning("Skipping unsafe export path: %s", note.path)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                content = note.raw_markdown or render_markdown(note.metadata, note.body)
                dest.write_text(content, encoding="utf-8")
                exported += 1

            return exported
        except Exception:
            outcome = "error"
            raise
        finally:
            self._emit_audit(ctx, "export_directory", start, path=str(out_dir), outcome=outcome)


def build_service(settings: Settings | None = None) -> PCXService:
    """Construct a wired PCXService from Settings."""
    cfg = settings or Settings()
    store = build_store(cfg)
    embedder = create_embedding_provider(cfg)
    policy = PolicyEnforcer(cfg)
    reranker = create_reranker(cfg)
    return PCXService(
        store=store,
        embedder=embedder,
        policy=policy,
        settings=cfg,
        reranker=reranker,
    )
