"""End-to-end tests for PCXService and MCPServer using InMemoryDocumentStore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from pcx.config import Settings
from pcx.embeddings import FakeEmbeddingProvider
from pcx.mcp_server import create_mcp_server
from pcx.models import PolicyContext, SearchFilters, SearchMode, SectionOp
from pcx.policy import PolicyEnforcer, PolicyError
from pcx.service import PCXService
from pcx.store.memory import InMemoryDocumentStore


@pytest.fixture
def settings() -> Settings:
    return Settings(
        store_backend="memory",
        embedding_provider="fake",
        embedding_dimensions=384,
        default_timezone="Europe/Istanbul",
    )


@pytest.fixture
def service(settings: Settings) -> PCXService:
    store = InMemoryDocumentStore()
    store.init_schema()
    embedder = FakeEmbeddingProvider(dimensions=384)
    policy = PolicyEnforcer(settings)
    return PCXService(store=store, embedder=embedder, policy=policy, settings=settings)


@pytest.fixture
def default_ctx() -> PolicyContext:
    return PolicyContext(client_id="test", allow_restricted=False, allow_write=True)


@pytest.fixture
def restricted_ctx() -> PolicyContext:
    return PolicyContext(client_id="admin", allow_restricted=True, allow_write=True)


def test_upsert_read_list_search_related_and_update_section(
    service: PCXService,
    default_ctx: PolicyContext,
) -> None:
    created_alpha = service.upsert_note(
        default_ctx,
        "Projects/alpha.md",
        "# Alpha Project\n\n## Goals\n\nBuild [[Projects/beta|Beta]] integration.\n",
        metadata={"type": "project", "tags": ["infra", "k3s"], "created": "2025-01-10"},
    )
    assert created_alpha.path == "Projects/alpha.md"
    assert created_alpha.metadata.created == "2025-01-10"
    assert created_alpha.metadata.updated is not None

    service.upsert_note(
        default_ctx,
        "Projects/beta.md",
        "# Beta Service\n\nHandles vector indexing and BM25 search.\n",
        metadata={"type": "project", "tags": ["search"]},
    )

    # Updating preserves original created date
    updated_alpha = service.upsert_note(
        default_ctx,
        "Projects/alpha.md",
        "# Alpha Project\n\n## Goals\n\nBuild [[Projects/beta|Beta]] integration.\n",
        metadata={"type": "project", "tags": ["infra", "k3s"]},
    )
    assert updated_alpha.metadata.created == "2025-01-10"

    # read_note returns note fields + outgoing/incoming links
    beta_read = service.read_note(default_ctx, "Projects/beta.md")
    assert beta_read["title"] == "Beta Service"
    assert any(link["path"] == "Projects/alpha.md" for link in beta_read["incoming"])

    alpha_read = service.read_note(default_ctx, "Projects/alpha.md")
    assert any(link["path"] == "Projects/beta.md" for link in alpha_read["outgoing"])

    # list_notes filters
    listed = service.list_notes(default_ctx, prefix="Projects/", tag="k3s")
    assert [n.path for n in listed] == ["Projects/alpha.md"]

    # search_notes across modes
    for mode in (SearchMode.HYBRID, SearchMode.BM25, SearchMode.VECTOR):
        hits = service.search_notes(default_ctx, "vector indexing", mode=mode, top_k=5)
        assert any(h.path == "Projects/beta.md" for h in hits)

    # get_related_notes
    related = service.get_related_notes(default_ctx, "Projects/beta.md", depth=1)
    assert any(r.path == "Projects/alpha.md" and r.direction == "incoming" for r in related)

    # update_section replace, append, and create_if_missing
    after_replace = service.update_section(
        default_ctx,
        "Projects/alpha.md",
        "Goals",
        "Replaced goal content with [[Projects/beta]].",
        operation=SectionOp.REPLACE,
    )
    assert after_replace.metadata.created == "2025-01-10"
    assert "Replaced goal content" in after_replace.body

    after_append = service.update_section(
        default_ctx,
        "Projects/alpha.md",
        "Goals",
        "Appended milestone.",
        operation=SectionOp.APPEND,
    )
    assert "Appended milestone." in after_append.body

    after_create = service.update_section(
        default_ctx,
        "Projects/alpha.md",
        "Risks",
        "Low latency budget.",
        operation=SectionOp.REPLACE,
        create_if_missing=True,
    )
    assert "## Risks" in after_create.body
    assert "Low latency budget." in after_create.body


def test_append_inbox_creates_and_appends(
    service: PCXService,
    default_ctx: PolicyContext,
) -> None:
    first = service.append_inbox(default_ctx, "Check backup retention policy.")
    assert first.path.startswith("Inbox/")
    assert first.metadata.type == "inbox"
    assert "Check backup retention policy." in first.body

    second = service.append_inbox(default_ctx, "Verify Alertmanager routing.")
    assert second.path == first.path
    assert "Check backup retention policy." in second.body
    assert "Verify Alertmanager routing." in second.body

    titled = service.append_inbox(default_ctx, "Call registrar tomorrow.", title="Domain Renewal")
    assert titled.path.startswith("Inbox/")
    assert titled.path.endswith("-domain-renewal.md")
    assert "# Domain Renewal" in titled.body


def test_archive_write_denial(
    service: PCXService,
    default_ctx: PolicyContext,
    restricted_ctx: PolicyContext,
) -> None:
    with pytest.raises(PolicyError):
        service.upsert_note(default_ctx, "Archive/old-note.md", "# Old\n\nArchived.\n")

    with pytest.raises(PolicyError):
        service.upsert_note(restricted_ctx, "Archive/old-note.md", "# Old\n\nArchived.\n")

    # Seed an archived note directly in store to verify update_section denial too
    service.store.upsert_note(
        *__import__("pcx.markdown", fromlist=["parse_note"]).parse_note(
            "Archive/frozen.md",
            "---\ntype: note\nstatus: archived\n---\n\n# Frozen\n\n## Notes\n\nLocked.\n",
        )
    )
    with pytest.raises(PolicyError):
        service.update_section(default_ctx, "Archive/frozen.md", "Notes", "Try edit")


def test_restricted_gating(
    service: PCXService,
    default_ctx: PolicyContext,
    restricted_ctx: PolicyContext,
) -> None:
    service.upsert_note(
        default_ctx,
        "Notes/public-ref.md",
        "# Public Ref\n\nMentions [[People/alice]].\n",
        metadata={"type": "note", "sensitivity": "private"},
    )
    service.upsert_note(
        restricted_ctx,
        "People/alice.md",
        "# Alice\n\nSensitive medical checkup details.\n",
        metadata={"type": "person", "sensitivity": "restricted"},
    )
    service.upsert_note(
        restricted_ctx,
        "Notes/secret-plan.md",
        "# Secret Plan\n\nConfidential roadmap.\n",
        metadata={"type": "note", "sensitivity": "restricted"},
    )

    # Default context cannot read restricted notes
    with pytest.raises(PolicyError):
        service.read_note(default_ctx, "People/alice.md")
    with pytest.raises(PolicyError):
        service.read_note(default_ctx, "Notes/secret-plan.md")

    # Default context cannot bypass via include_restricted=True
    listed = service.list_notes(default_ctx, include_restricted=True)
    assert [n.path for n in listed] == ["Notes/public-ref.md"]

    hits = service.search_notes(
        default_ctx,
        "medical checkup",
        mode=SearchMode.HYBRID,
        filters=SearchFilters(include_restricted=True),
    )
    assert all(h.path not in {"People/alice.md", "Notes/secret-plan.md"} for h in hits)

    related = service.get_related_notes(default_ctx, "Notes/public-ref.md", include_restricted=True)
    assert all(r.path != "People/alice.md" for r in related)

    # Restricted context with include_restricted=True sees everything
    alice = service.read_note(restricted_ctx, "People/alice.md")
    assert alice["title"] == "Alice"

    listed_all = service.list_notes(restricted_ctx, include_restricted=True)
    assert {n.path for n in listed_all} == {
        "Notes/public-ref.md",
        "People/alice.md",
        "Notes/secret-plan.md",
    }

    hits_all = service.search_notes(
        restricted_ctx,
        "medical checkup",
        mode=SearchMode.HYBRID,
        filters=SearchFilters(include_restricted=True),
    )
    assert any(h.path == "People/alice.md" for h in hits_all)


def test_ingest_and_export_directory(
    service: PCXService,
    default_ctx: PolicyContext,
    restricted_ctx: PolicyContext,
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    (vault / "Notes").mkdir(parents=True)
    (vault / "People").mkdir(parents=True)
    (vault / ".git").mkdir()
    (vault / ".obsidian").mkdir()
    (vault / ".trash").mkdir()

    (vault / "Notes" / "hello.md").write_text("# Hello\n\nVault note body.\n", encoding="utf-8")
    (vault / "People" / "bob.md").write_text(
        "---\nsensitivity: restricted\n---\n\n# Bob\n\nPrivate person note.\n",
        encoding="utf-8",
    )
    (vault / ".git" / "ignored.md").write_text("# Ignored\n", encoding="utf-8")
    (vault / ".obsidian" / "workspace.md").write_text("# Ignored\n", encoding="utf-8")
    (vault / ".trash" / "deleted.md").write_text("# Ignored\n", encoding="utf-8")

    # First ingest with restricted_ctx ingests both normal and restricted notes, ignores hidden dirs
    stats1 = service.ingest_directory(restricted_ctx, vault)
    assert stats1 == {"ingested": 2, "skipped": 0, "errors": 0}

    # Second ingest skips unchanged notes via content_hash
    stats2 = service.ingest_directory(restricted_ctx, vault)
    assert stats2 == {"ingested": 0, "skipped": 2, "errors": 0}

    # Export without restricted excludes People/bob.md
    out_public = tmp_path / "export_public"
    count_public = service.export_directory(default_ctx, out_public, include_restricted=True)
    assert count_public == 1
    assert (out_public / "Notes" / "hello.md").exists()
    assert not (out_public / "People" / "bob.md").exists()

    # Export with restricted context + include_restricted=True includes both
    out_all = tmp_path / "export_all"
    count_all = service.export_directory(restricted_ctx, out_all, include_restricted=True)
    assert count_all == 2
    assert (out_all / "Notes" / "hello.md").exists()
    assert (out_all / "People" / "bob.md").exists()


@pytest.mark.asyncio
async def test_mcp_server_end_to_end(
    service: PCXService,
    default_ctx: PolicyContext,
) -> None:
    mcp = create_mcp_server(service, default_ctx=default_ctx)
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "search_notes",
        "read_note",
        "list_notes",
        "get_related_notes",
        "append_inbox",
        "upsert_note",
        "update_section",
    }

    # 1. upsert_note
    upserted = await mcp.call_tool(
        "upsert_note",
        {
            "path": "Projects/mcp.md",
            "body": "# MCP Guide\n\n## Overview\n\nLinks to [[Notes/ref]].\n",
            "metadata": {"type": "guide", "tags": ["mcp"]},
        },
    )
    upserted_data = json.loads(upserted.content[0].text)
    assert upserted_data["path"] == "Projects/mcp.md"

    await mcp.call_tool(
        "upsert_note",
        {
            "path": "Notes/ref.md",
            "body": "# Reference\n\nReference details.\n",
        },
    )

    # 2. update_section
    updated = await mcp.call_tool(
        "update_section",
        {
            "path": "Projects/mcp.md",
            "heading": "Overview",
            "content": "Updated MCP overview linking [[Notes/ref]].",
            "operation": "replace",
        },
    )
    assert json.loads(updated.content[0].text)["path"] == "Projects/mcp.md"

    # 3. read_note
    read_res = await mcp.call_tool("read_note", {"path": "Projects/mcp.md"})
    read_data = json.loads(read_res.content[0].text)
    assert read_data["title"] == "MCP Guide"
    assert "Updated MCP overview" in read_data["body"]

    # 4. list_notes
    list_res = await mcp.call_tool("list_notes", {"prefix": "Projects/"})
    listed_items = [json.loads(block.text) for block in list_res.content]
    assert [item["path"] for item in listed_items] == ["Projects/mcp.md"]

    # 5. search_notes
    search_res = await mcp.call_tool(
        "search_notes",
        {"query": "Updated MCP overview", "mode": "hybrid", "top_k": 5},
    )
    search_items = [json.loads(block.text) for block in search_res.content]
    assert any(item["path"] == "Projects/mcp.md" for item in search_items)

    # 6. get_related_notes
    rel_res = await mcp.call_tool("get_related_notes", {"path": "Projects/mcp.md", "depth": 1})
    rel_items = [json.loads(block.text) for block in rel_res.content]
    assert any(item["path"] == "Notes/ref.md" for item in rel_items)

    # 7. append_inbox
    inbox_res = await mcp.call_tool(
        "append_inbox",
        {"content": "Review MCP server metrics.", "title": "Metrics"},
    )
    inbox_data = json.loads(inbox_res.content[0].text)
    assert inbox_data["path"].startswith("Inbox/")

    # PolicyError surfaces cleanly as ToolError
    with pytest.raises(ToolError, match="Archive"):
        await mcp.call_tool(
            "upsert_note",
            {"path": "Archive/denied.md", "body": "# Denied\n"},
        )
