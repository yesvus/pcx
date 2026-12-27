"""Tests for bidirectional local vault mirror and incremental VaultSyncWorker."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pcx.config import Settings
from pcx.embeddings import FakeEmbeddingProvider
from pcx.models import PolicyContext, SectionOp
from pcx.policy import PolicyEnforcer
from pcx.service import PCXService
from pcx.store.memory import InMemoryDocumentStore
from pcx.sync_worker import VaultSyncWorker


def _build_test_service(mirror_dir: Path | None = None) -> tuple[PCXService, Settings]:
    settings = Settings(
        store_backend="memory",
        embedding_provider="fake",
        embedding_dimensions=384,
        default_timezone="Europe/Istanbul",
        vault_mirror_dir=str(mirror_dir) if mirror_dir is not None else None,
    )
    store = InMemoryDocumentStore()
    store.init_schema()
    embedder = FakeEmbeddingProvider(dimensions=384)
    policy = PolicyEnforcer(settings)
    return PCXService(store=store, embedder=embedder, policy=policy, settings=settings), settings


def test_settings_vault_mirror_env_vars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PCX_VAULT_MIRROR_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("PCX_VAULT_SYNC_INTERVAL_SECONDS", "15")
    monkeypatch.setenv("PCX_VAULT_SYNC_ALLOW_RESTRICTED", "true")

    settings = Settings()
    assert settings.vault_mirror_dir == str(tmp_path / "vault")
    assert settings.vault_sync_interval_seconds == 15
    assert settings.vault_sync_allow_restricted is True


def test_atomic_mirror_writes_on_mutations(tmp_path: Path) -> None:
    mirror_dir = tmp_path / "vault"
    service, _ = _build_test_service(mirror_dir)
    ctx = PolicyContext(client_id="test", allow_restricted=False, allow_write=True)

    # upsert_note
    upserted = service.upsert_note(
        ctx,
        "Projects/mirror-test.md",
        "# Mirror Test\n\n## Status\n\nInitial state.\n",
        metadata={"type": "project", "tags": ["sync"]},
    )
    note_file = mirror_dir / "Projects" / "mirror-test.md"
    assert note_file.exists()
    assert note_file.read_text(encoding="utf-8") == upserted.raw_markdown

    # update_section
    updated = service.update_section(
        ctx,
        "Projects/mirror-test.md",
        "Status",
        "Updated atomically.",
        operation=SectionOp.REPLACE,
    )
    assert note_file.read_text(encoding="utf-8") == updated.raw_markdown

    # append_inbox
    inbox = service.append_inbox(ctx, "Captured quick thought.", title="Sync Check")
    inbox_file = mirror_dir / inbox.path
    assert inbox_file.exists()
    assert inbox_file.read_text(encoding="utf-8") == inbox.raw_markdown

    # No leftover temporary files
    leftovers = list(mirror_dir.rglob(".pcx-tmp-*"))
    assert leftovers == []


def test_mirror_traversal_guard_blocks_symlink_escape(tmp_path: Path) -> None:
    mirror_dir = tmp_path / "vault"
    outside_dir = tmp_path / "outside"
    (mirror_dir / "Notes").mkdir(parents=True)
    outside_dir.mkdir(parents=True)
    outside_target = outside_dir / "escaped.md"
    outside_target.write_text("original", encoding="utf-8")

    (mirror_dir / "Notes" / "escape.md").symlink_to(outside_target)

    service, _ = _build_test_service(mirror_dir)
    ctx = PolicyContext(client_id="test", allow_restricted=False, allow_write=True)

    service.upsert_note(ctx, "Notes/escape.md", "# Attempted Escape\n")
    assert outside_target.read_text(encoding="utf-8") == "original"


def test_bootstrap_exports_db_notes_into_empty_mirror_dir(tmp_path: Path) -> None:
    service, _ = _build_test_service(mirror_dir=None)
    ctx = PolicyContext(client_id="test", allow_restricted=False, allow_write=True)
    restricted_ctx = PolicyContext(client_id="admin", allow_restricted=True, allow_write=True)

    service.upsert_note(ctx, "Notes/alpha.md", "# Alpha\n\nExisting DB note.\n")
    service.upsert_note(
        restricted_ctx,
        "People/secret.md",
        "# Secret\n\nRestricted note.\n",
        metadata={"sensitivity": "restricted"},
    )

    mirror_dir = tmp_path / "empty_vault"
    # Even with Syncthing metadata dir present, mirror is considered empty of .md notes
    (mirror_dir / ".stfolder").mkdir(parents=True)
    (mirror_dir / ".stfolder" / "marker.md").write_text("# Ignore\n", encoding="utf-8")

    worker = VaultSyncWorker(service, mirror_dir, allow_restricted=False)
    stats = worker.bootstrap()

    assert (mirror_dir / "Notes" / "alpha.md").exists()
    assert not (mirror_dir / "People" / "secret.md").exists()
    assert stats == {"ingested": 0, "skipped": 1, "errors": 0}


def test_sync_once_ingests_new_and_edited_skips_unchanged_and_ignored(tmp_path: Path) -> None:
    mirror_dir = tmp_path / "vault"
    (mirror_dir / "Notes").mkdir(parents=True)
    (mirror_dir / ".stfolder").mkdir()
    (mirror_dir / ".stversions").mkdir()
    (mirror_dir / ".git").mkdir()
    (mirror_dir / ".obsidian").mkdir()
    (mirror_dir / ".trash").mkdir()

    note_file = mirror_dir / "Notes" / "hello.md"
    note_file.write_text("# Hello\n\nFirst version.\n", encoding="utf-8")

    # Ignored files and directories
    (mirror_dir / ".stfolder" / "meta.md").write_text("# Meta\n", encoding="utf-8")
    (mirror_dir / ".stversions" / "old.md").write_text("# Old\n", encoding="utf-8")
    (mirror_dir / ".git" / "ignored.md").write_text("# Git\n", encoding="utf-8")
    (mirror_dir / ".obsidian" / "ws.md").write_text("# Obsidian\n", encoding="utf-8")
    (mirror_dir / ".trash" / "del.md").write_text("# Trash\n", encoding="utf-8")
    (mirror_dir / "Notes" / ".syncthing.hello.md.tmp").write_text("# Tmp\n", encoding="utf-8")

    service, _ = _build_test_service(mirror_dir=None)
    ctx = PolicyContext(client_id="reader", allow_restricted=False, allow_write=False)
    worker = VaultSyncWorker(service, mirror_dir, allow_restricted=False)

    # First pass ingests only Notes/hello.md
    stats1 = worker.sync_once()
    assert stats1 == {"ingested": 1, "skipped": 0, "errors": 0}
    assert "First version." in service.read_note(ctx, "Notes/hello.md")["body"]

    # Second pass skips unchanged file in O(stat) without calling ingest_file
    ingest_spy = MagicMock(wraps=service.ingest_file)
    service.ingest_file = ingest_spy  # type: ignore[method-assign]
    stats2 = worker.sync_once()
    assert stats2 == {"ingested": 0, "skipped": 1, "errors": 0}
    ingest_spy.assert_not_called()

    # External edit triggers re-ingest
    new_content = "# Hello\n\nSecond updated version with more detail.\n"
    note_file.write_text(new_content, encoding="utf-8")
    stat = note_file.stat()
    os.utime(note_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    stats3 = worker.sync_once()
    assert stats3 == {"ingested": 1, "skipped": 0, "errors": 0}
    assert ingest_spy.call_count == 1
    assert "Second updated version" in service.read_note(ctx, "Notes/hello.md")["body"]


def test_sync_once_respects_allow_restricted(tmp_path: Path) -> None:
    mirror_dir = tmp_path / "vault"
    (mirror_dir / "Notes").mkdir(parents=True)
    (mirror_dir / "People").mkdir(parents=True)

    (mirror_dir / "Notes" / "public.md").write_text("# Public\n\nNormal note.\n", encoding="utf-8")
    (mirror_dir / "People" / "alice.md").write_text("# Alice\n\nPerson note.\n", encoding="utf-8")
    (mirror_dir / "Notes" / "flagged.md").write_text(
        "---\nsensitivity: restricted\n---\n\n# Flagged\n\nSensitive note.\n",
        encoding="utf-8",
    )

    service, _ = _build_test_service(mirror_dir=None)
    worker_no_restricted = VaultSyncWorker(service, mirror_dir, allow_restricted=False)
    stats_no = worker_no_restricted.sync_once()
    assert stats_no == {"ingested": 1, "skipped": 2, "errors": 0}

    assert service.store.get_note("Notes/public.md") is not None
    assert service.store.get_note("People/alice.md") is None
    assert service.store.get_note("Notes/flagged.md") is None

    worker_restricted = VaultSyncWorker(service, mirror_dir, allow_restricted=True)
    stats_yes = worker_restricted.sync_once()
    assert stats_yes == {"ingested": 2, "skipped": 1, "errors": 0}
    assert service.store.get_note("People/alice.md") is not None
    assert service.store.get_note("Notes/flagged.md") is not None


def test_worker_start_stop_lifecycle(tmp_path: Path) -> None:
    mirror_dir = tmp_path / "vault"
    mirror_dir.mkdir(parents=True)
    service, _ = _build_test_service(mirror_dir=None)

    worker = VaultSyncWorker(service, mirror_dir, interval_seconds=1)
    worker.start()
    worker.start()  # idempotent
    try:
        (mirror_dir / "Notes").mkdir()
        (mirror_dir / "Notes" / "live.md").write_text("# Live\n\nSynced by thread.\n")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and service.store.get_note("Notes/live.md") is None:
            time.sleep(0.05)
        assert service.store.get_note("Notes/live.md") is not None
    finally:
        worker.stop()
