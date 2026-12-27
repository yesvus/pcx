"""Incremental local vault mirror synchronization worker for PCX."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from pcx.models import PolicyContext
from pcx.policy import PolicyError
from pcx.service import _INGEST_SKIP_DIRS, PCXService

logger = logging.getLogger(__name__)


def _is_ignored_path(rel_path: Path) -> bool:
    """Return True for skipped metadata/version dirs and Syncthing temp files."""
    if any(part in _INGEST_SKIP_DIRS for part in rel_path.parts):
        return True
    name = rel_path.name
    return name.startswith(".syncthing.") and name.endswith(".tmp")


class VaultSyncWorker:
    """Background worker syncing Markdown changes from a local mirror directory into PCX."""

    def __init__(
        self,
        service: PCXService,
        mirror_dir: Path,
        *,
        interval_seconds: int = 30,
        allow_restricted: bool = False,
    ) -> None:
        self.service = service
        self.mirror_dir = mirror_dir.expanduser().resolve()
        self.interval_seconds = interval_seconds
        self.allow_restricted = allow_restricted
        self._stat_cache: dict[str, tuple[int, int]] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sync_lock = threading.Lock()

    def _sync_context(self) -> PolicyContext:
        return PolicyContext(
            client_id="vault-sync",
            allow_restricted=self.allow_restricted,
            allow_write=True,
        )

    def _export_context(self) -> PolicyContext:
        return PolicyContext(
            client_id="vault-sync",
            allow_restricted=self.allow_restricted,
            allow_write=False,
        )

    def _iter_markdown_files(self) -> list[tuple[str, Path]]:
        files: list[tuple[str, Path]] = []
        for file_path in sorted(self.mirror_dir.rglob("*.md")):
            rel_path = file_path.relative_to(self.mirror_dir)
            if _is_ignored_path(rel_path):
                continue
            if not file_path.is_file():
                continue
            try:
                resolved = file_path.resolve()
                if not resolved.is_relative_to(self.mirror_dir):
                    logger.warning("Skipping symlink outside mirror dir: %s", rel_path.as_posix())
                    continue
            except OSError as exc:
                logger.warning("Failed to resolve %s: %s", rel_path.as_posix(), exc)
                continue
            files.append((rel_path.as_posix(), file_path))
        return files

    def bootstrap(self) -> dict[str, int]:
        """Ensure mirror_dir exists, export DB notes if empty, then run an initial sync."""
        self.mirror_dir.mkdir(parents=True, exist_ok=True)
        existing_md = self._iter_markdown_files()
        if not existing_md:
            exported = self.service.export_directory(
                self._export_context(),
                self.mirror_dir,
                include_restricted=self.allow_restricted,
            )
            logger.info("Bootstrapped %d notes into empty mirror dir %s", exported, self.mirror_dir)
        return self.sync_once()

    def sync_once(self) -> dict[str, int]:
        """Scan mirror_dir and incrementally ingest new or changed Markdown files."""
        with self._sync_lock:
            if not self.mirror_dir.exists() or not self.mirror_dir.is_dir():
                logger.warning("Mirror directory does not exist: %s", self.mirror_dir)
                return {"ingested": 0, "skipped": 0, "errors": 1}

            ctx = self._sync_context()
            ingested = 0
            skipped = 0
            errors = 0

            for rel_posix, file_path in self._iter_markdown_files():
                try:
                    stat = file_path.stat()
                except OSError as exc:
                    logger.warning("Failed to stat %s: %s", rel_posix, exc)
                    errors += 1
                    continue

                stat_key = (stat.st_mtime_ns, stat.st_size)
                if self._stat_cache.get(rel_posix) == stat_key:
                    skipped += 1
                    continue

                try:
                    result = self.service.ingest_file(ctx, self.mirror_dir, file_path)
                    self._stat_cache[rel_posix] = stat_key
                    if result == "ingested":
                        ingested += 1
                    else:
                        skipped += 1
                except PolicyError as exc:
                    logger.debug("Skipping policy-denied note %s: %s", rel_posix, exc)
                    self._stat_cache[rel_posix] = stat_key
                    skipped += 1
                except Exception as exc:
                    logger.warning("Failed to sync %s: %s", rel_posix, exc)
                    errors += 1

            return {"ingested": ingested, "skipped": skipped, "errors": errors}

    def _run_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.interval_seconds):
            try:
                stats = self.sync_once()
                if stats["ingested"] or stats["errors"]:
                    logger.info("Vault sync completed: %s", stats)
            except Exception:
                logger.exception("Vault sync cycle failed")

    def start(self) -> None:
        """Start the background polling thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="pcx-vault-sync",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the background thread to stop and wait for clean shutdown."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
            self._thread = None
