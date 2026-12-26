"""Unit tests for pcx.policy."""

from __future__ import annotations

import logging

import pytest

from pcx.config import Settings
from pcx.models import PolicyContext, Sensitivity
from pcx.policy import PolicyEnforcer, PolicyError


@pytest.fixture
def enforcer() -> PolicyEnforcer:
    return PolicyEnforcer(Settings())


def test_normalize_path_valid_and_slashes(enforcer: PolicyEnforcer) -> None:
    assert enforcer.normalize_path("Projects/pcx.md") == "Projects/pcx.md"
    assert enforcer.normalize_path("./Projects/pcx.md") == "Projects/pcx.md"
    assert enforcer.normalize_path("Projects\\sub\\pcx.md") == "Projects/sub/pcx.md"
    assert enforcer.normalize_path("Projects//sub/./pcx.md") == "Projects/sub/pcx.md"
    assert enforcer.normalize_path("Projects/alpha") == "Projects/alpha"


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "notes\x00.md",
        "../secret.md",
        "Projects/../../etc/passwd",
        "Projects/../secret.md",
        "/etc/passwd",
        "/Projects/alpha.md",
        "C:\\Users\\secret.md",
        "C:/Users/secret.md",
        "Projects/",
        "./",
    ],
)
def test_normalize_path_rejects_traversal_and_invalid(
    enforcer: PolicyEnforcer, bad_path: str
) -> None:
    with pytest.raises(PolicyError):
        enforcer.normalize_path(bad_path)


def test_effective_sensitivity_prefixes_case_insensitive(enforcer: PolicyEnforcer) -> None:
    assert (
        enforcer.effective_sensitivity("People/ali.md", Sensitivity.PUBLIC)
        == Sensitivity.RESTRICTED
    )
    assert (
        enforcer.effective_sensitivity("people/ali.md", Sensitivity.PRIVATE)
        == Sensitivity.RESTRICTED
    )
    assert (
        enforcer.effective_sensitivity("Health/checkup.md", Sensitivity.PUBLIC)
        == Sensitivity.RESTRICTED
    )
    assert (
        enforcer.effective_sensitivity("Finance/2026.md", Sensitivity.PRIVATE)
        == Sensitivity.RESTRICTED
    )
    assert (
        enforcer.effective_sensitivity("Projects/pcx.md", Sensitivity.PRIVATE)
        == Sensitivity.PRIVATE
    )
    assert (
        enforcer.effective_sensitivity("PeopleOther/note.md", Sensitivity.PUBLIC)
        == Sensitivity.PUBLIC
    )


def test_check_read_enforces_restricted(enforcer: PolicyEnforcer) -> None:
    restricted_ctx = PolicyContext(allow_restricted=False)
    allowed_ctx = PolicyContext(allow_restricted=True)

    enforcer.check_read(restricted_ctx, "Projects/pcx.md", Sensitivity.PRIVATE)

    with pytest.raises(PolicyError):
        enforcer.check_read(restricted_ctx, "Projects/secret.md", Sensitivity.RESTRICTED)

    with pytest.raises(PolicyError):
        enforcer.check_read(restricted_ctx, "People/ali.md", Sensitivity.PUBLIC)

    enforcer.check_read(allowed_ctx, "Projects/secret.md", Sensitivity.RESTRICTED)
    enforcer.check_read(allowed_ctx, "People/ali.md", Sensitivity.PUBLIC)


def test_check_write_blocks_archive_readonly_and_restricted(enforcer: PolicyEnforcer) -> None:
    writer_no_restricted = PolicyContext(allow_write=True, allow_restricted=False)
    writer_full = PolicyContext(allow_write=True, allow_restricted=True)
    readonly_ctx = PolicyContext(allow_write=False, allow_restricted=True)

    with pytest.raises(PolicyError, match="Write access denied"):
        enforcer.check_write(readonly_ctx, "Projects/pcx.md", Sensitivity.PRIVATE)

    with pytest.raises(PolicyError, match="read-only prefix"):
        enforcer.check_write(writer_full, "Archive/2025/old.md", Sensitivity.PUBLIC)

    with pytest.raises(PolicyError, match="read-only prefix"):
        enforcer.check_write(writer_full, "archive/old.md", Sensitivity.PUBLIC)

    with pytest.raises(PolicyError, match="Restricted"):
        enforcer.check_write(writer_no_restricted, "Health/lab.md", Sensitivity.PUBLIC)

    with pytest.raises(PolicyError, match="Restricted"):
        enforcer.check_write(writer_no_restricted, "Projects/private.md", Sensitivity.RESTRICTED)

    enforcer.check_write(writer_no_restricted, "Projects/pcx.md", Sensitivity.PRIVATE)
    enforcer.check_write(writer_full, "Health/lab.md", Sensitivity.RESTRICTED)


def test_can_include_restricted(enforcer: PolicyEnforcer) -> None:
    assert enforcer.can_include_restricted(PolicyContext(allow_restricted=False), True) is False
    assert enforcer.can_include_restricted(PolicyContext(allow_restricted=True), False) is False
    assert enforcer.can_include_restricted(PolicyContext(allow_restricted=True), True) is True


def test_audit_event_logs_structured_metadata_only(
    enforcer: PolicyEnforcer, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = PolicyContext(client_id="mcp-client-1", allow_restricted=False, allow_write=True)
    with caplog.at_level(logging.INFO, logger="pcx.audit"):
        event = enforcer.audit_event(
            ctx,
            "read_note",
            path="Projects/pcx.md",
            outcome="ok",
            latency_ms=12.3456,
        )

    assert event == {
        "client_id": "mcp-client-1",
        "allow_restricted": False,
        "allow_write": True,
        "tool": "read_note",
        "path": "Projects/pcx.md",
        "outcome": "ok",
        "latency_ms": 12.346,
    }
    assert len(caplog.records) == 1
    assert "read_note" in caplog.records[0].message
    assert "Projects/pcx.md" in caplog.records[0].message
