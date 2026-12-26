"""MCP server exposing PCX knowledge base tools via MCPServer."""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import JSONResponse

from pcx.models import Note, PolicyContext, SearchFilters, SearchMode, SectionOp
from pcx.policy import PolicyError
from pcx.service import PCXService


def _note_mutation_payload(note: Note) -> dict[str, Any]:
    return {
        "path": note.path,
        "title": note.title,
        "metadata": note.metadata.to_frontmatter_dict(),
        "content_hash": note.content_hash,
        "tags": note.tags,
        "links": [link.model_dump(mode="json") for link in note.links],
    }


def create_mcp_server(
    service: PCXService,
    default_ctx: PolicyContext | None = None,
) -> MCPServer:
    """Create and configure an MCPServer instance wired to PCXService."""
    ctx = default_ctx or PolicyContext(
        client_id="mcp",
        allow_restricted=service.settings.allow_restricted_default,
        allow_write=True,
    )

    mcp = MCPServer(
        name="pcx",
        title="Personal Context Server",
        description="Self-hosted Markdown Personal Knowledge Base (PKB) MCP server.",
        version="0.1.0",
    )

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @mcp.tool()
    def search_notes(
        query: str,
        mode: str = "hybrid",
        prefix: str | None = None,
        type: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        top_k: int = 10,
        include_restricted: bool = False,
    ) -> list[dict[str, Any]]:
        """Search Markdown notes using hybrid (BM25 + vector), BM25, or vector retrieval."""
        try:
            search_mode = SearchMode(mode)
            filters = SearchFilters(
                prefix=prefix,
                type=type,
                status=status,
                tag=tag,
                include_restricted=include_restricted,
            )
            results = service.search_notes(
                ctx,
                query,
                mode=search_mode,
                filters=filters,
                top_k=top_k,
            )
            return [r.model_dump(mode="json") for r in results]
        except (PolicyError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    def read_note(path: str) -> dict[str, Any]:
        """Read a Markdown note by vault-relative path, including outgoing and incoming links."""
        try:
            return service.read_note(ctx, path)
        except (PolicyError, FileNotFoundError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    def list_notes(
        prefix: str | None = None,
        type: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        include_restricted: bool = False,
    ) -> list[dict[str, Any]]:
        """List note summaries filtered by folder prefix, type, status, or tag."""
        try:
            summaries = service.list_notes(
                ctx,
                prefix=prefix,
                note_type=type,
                status=status,
                tag=tag,
                include_restricted=include_restricted,
            )
            return [s.model_dump(mode="json") for s in summaries]
        except (PolicyError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    def get_related_notes(
        path: str,
        depth: int = 1,
        include_restricted: bool = False,
    ) -> list[dict[str, Any]]:
        """Return notes linked from or linking to the specified note up to the requested depth."""
        try:
            related = service.get_related_notes(
                ctx,
                path,
                depth=depth,
                include_restricted=include_restricted,
            )
            return [r.model_dump(mode="json") for r in related]
        except (PolicyError, FileNotFoundError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    def append_inbox(
        content: str,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Capture a quick note or entry into a timestamped Markdown note under Inbox/."""
        try:
            note = service.append_inbox(ctx, content, title=title)
            return _note_mutation_payload(note)
        except (PolicyError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    def upsert_note(
        path: str,
        body: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create or replace a Markdown note at the given path, updating chunks and embeddings."""
        try:
            note = service.upsert_note(ctx, path, body, metadata=metadata)
            return _note_mutation_payload(note)
        except (PolicyError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool()
    def update_section(
        path: str,
        heading: str,
        content: str,
        operation: str = "replace",
        create_if_missing: bool = False,
    ) -> dict[str, Any]:
        """Update, append to, or prepend to a Markdown heading section in an existing note."""
        try:
            section_op = SectionOp(operation)
            note = service.update_section(
                ctx,
                path,
                heading,
                content,
                operation=section_op,
                create_if_missing=create_if_missing,
            )
            return _note_mutation_payload(note)
        except (PolicyError, FileNotFoundError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    return mcp
