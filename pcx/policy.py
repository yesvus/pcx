"""Policy enforcement point (PEP) for path safety, sensitivity, and audit logging."""

from __future__ import annotations

import json
import logging
import re

from pcx.config import Settings
from pcx.models import PolicyContext, Sensitivity

audit_logger = logging.getLogger("pcx.audit")

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class PolicyError(PermissionError):
    """Raised when a policy rule blocks path access or mutation."""


class PolicyEnforcer:
    """Enforces path normalization, sensitivity access control, and read-only rules."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @staticmethod
    def _normalize_prefix(prefix: str) -> str:
        clean = prefix.replace("\\", "/").strip()
        while clean.startswith("./"):
            clean = clean[2:]
        clean = clean.lstrip("/")
        return clean.rstrip("/").lower() + "/"

    def normalize_path(self, path: str) -> str:
        """Validate and normalize a vault-relative note path."""
        if not path or not path.strip():
            raise PolicyError("Note path must not be empty")
        if "\x00" in path:
            raise PolicyError("Note path must not contain null bytes")

        normalized = path.replace("\\", "/").strip()

        if normalized.startswith("/") or _DRIVE_PREFIX_RE.match(normalized):
            raise PolicyError(f"Absolute paths are not allowed: {path}")

        while normalized.startswith("./"):
            normalized = normalized[2:]

        if not normalized or normalized.endswith("/"):
            raise PolicyError(f"Invalid note path: {path}")

        raw_parts = [part for part in normalized.split("/") if part]
        if not raw_parts:
            raise PolicyError(f"Invalid note path: {path}")

        clean_parts: list[str] = []
        for part in raw_parts:
            if part == "..":
                raise PolicyError(f"Path traversal is not allowed: {path}")
            if part == ".":
                continue
            clean_parts.append(part)

        if not clean_parts:
            raise PolicyError(f"Invalid note path: {path}")

        return "/".join(clean_parts)

    def effective_sensitivity(self, path: str, declared: Sensitivity) -> Sensitivity:
        """Return RESTRICTED if path falls under a restricted prefix, else declared."""
        norm_lower = self.normalize_path(path).lower()
        for prefix in self._settings.restricted_prefixes:
            pref = self._normalize_prefix(prefix)
            if norm_lower.startswith(pref):
                return Sensitivity.RESTRICTED
        return declared

    def check_read(self, ctx: PolicyContext, path: str, sensitivity: Sensitivity) -> None:
        """Authorize read access for the given path and declared sensitivity."""
        norm = self.normalize_path(path)
        effective = self.effective_sensitivity(norm, sensitivity)
        if effective == Sensitivity.RESTRICTED and not ctx.allow_restricted:
            raise PolicyError(f"Restricted note access denied: {norm}")

    def check_write(self, ctx: PolicyContext, path: str, sensitivity: Sensitivity) -> None:
        """Authorize write access, blocking read-only prefixes and unauthorized restricted paths."""
        if not ctx.allow_write:
            raise PolicyError("Write access denied for this context")

        norm = self.normalize_path(path)
        norm_lower = norm.lower()
        for prefix in self._settings.readonly_prefixes:
            pref = self._normalize_prefix(prefix)
            if norm_lower.startswith(pref):
                raise PolicyError(f"Write access denied for read-only prefix: {norm}")

        self.check_read(ctx, norm, sensitivity)

    def can_include_restricted(self, ctx: PolicyContext, requested: bool) -> bool:
        """Return True only when both context allows restricted and caller requested it."""
        return bool(ctx.allow_restricted and requested)

    def audit_event(
        self,
        ctx: PolicyContext,
        tool: str,
        *,
        path: str | None = None,
        outcome: str = "ok",
        latency_ms: float = 0.0,
    ) -> dict[str, object]:
        """Log structured audit metadata without note contents, bodies, or raw queries."""
        event: dict[str, object] = {
            "client_id": ctx.client_id,
            "allow_restricted": ctx.allow_restricted,
            "allow_write": ctx.allow_write,
            "tool": tool,
            "path": path,
            "outcome": outcome,
            "latency_ms": round(latency_ms, 3),
        }
        audit_logger.info("pcx.audit %s", json.dumps(event, ensure_ascii=False))
        return event
