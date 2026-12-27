"""Typer CLI for PCX (migrate, serve, ingest, export)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Literal, cast

import typer

from pcx.config import Settings
from pcx.mcp_server import create_mcp_server
from pcx.models import PolicyContext
from pcx.service import build_service, build_store
from pcx.sync_worker import VaultSyncWorker

app = typer.Typer(name="pcx", help="Personal Context Server (PCX) CLI.")


@app.command()
def migrate() -> None:
    """Initialize or migrate the configured DocumentStore schema."""
    settings = Settings()
    store = build_store(settings)
    store.init_schema()
    typer.echo(f"Schema initialized for backend={settings.store_backend}.")


@app.command()
def serve(
    host: Annotated[
        str | None,
        typer.Option(help="Bind host for streamable-http transport."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(help="Bind port for streamable-http transport."),
    ] = None,
    transport: Annotated[
        str | None,
        typer.Option(help="MCP transport ('streamable-http' or 'stdio')."),
    ] = None,
    allow_restricted: Annotated[
        bool | None,
        typer.Option(
            "--allow-restricted/--no-allow-restricted",
            help="Allow restricted notes in the default MCP policy context.",
        ),
    ] = None,
) -> None:
    """Run the PCX MCP server."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()
    effective_host = host if host is not None else settings.host
    effective_port = port if port is not None else settings.port
    effective_transport = transport if transport is not None else settings.transport
    effective_restricted = (
        allow_restricted if allow_restricted is not None else settings.allow_restricted_default
    )

    if effective_transport not in ("streamable-http", "stdio"):
        raise typer.BadParameter("transport must be 'streamable-http' or 'stdio'")

    service = build_service(settings)
    ctx = PolicyContext(
        client_id="mcp",
        allow_restricted=effective_restricted,
        allow_write=True,
    )
    mcp = create_mcp_server(service, default_ctx=ctx)
    worker: VaultSyncWorker | None = None
    if settings.vault_mirror_dir:
        worker = VaultSyncWorker(
            service,
            Path(settings.vault_mirror_dir),
            interval_seconds=settings.vault_sync_interval_seconds,
            allow_restricted=settings.vault_sync_allow_restricted,
        )
        stats = worker.bootstrap()
        logging.getLogger(__name__).info(
            "Vault sync bootstrapped dir=%s stats=%s",
            settings.vault_mirror_dir,
            stats,
        )
        worker.start()

    try:
        if effective_transport == "stdio":
            mcp.run(transport="stdio")
        else:
            mcp.run(
                transport=cast(Literal["streamable-http"], effective_transport),
                host=effective_host,
                port=effective_port,
            )
    finally:
        if worker is not None:
            worker.stop()


@app.command()
def ingest(
    directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
            help="Root directory of the Markdown vault to ingest.",
        ),
    ],
    allow_restricted: Annotated[
        bool,
        typer.Option(
            "--allow-restricted",
            help="Allow ingesting notes under restricted prefixes or with sensitivity: restricted.",
        ),
    ] = False,
) -> None:
    """Ingest Markdown notes from a directory into the configured store."""
    settings = Settings()
    service = build_service(settings)
    ctx = PolicyContext(
        client_id="cli-ingest",
        allow_restricted=allow_restricted or settings.allow_restricted_default,
        allow_write=True,
    )
    stats = service.ingest_directory(ctx, directory)
    typer.echo(
        f"Ingested: {stats['ingested']}, Skipped: {stats['skipped']}, Errors: {stats['errors']}"
    )


@app.command()
def export(
    directory: Annotated[
        Path,
        typer.Argument(
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
            help="Target directory for the one-way Markdown mirror.",
        ),
    ],
    include_restricted: Annotated[
        bool,
        typer.Option(
            "--include-restricted",
            help="Include restricted notes in the exported directory.",
        ),
    ] = False,
) -> None:
    """Export notes from the store to a local Markdown directory."""
    settings = Settings()
    service = build_service(settings)
    ctx = PolicyContext(
        client_id="cli-export",
        allow_restricted=include_restricted or settings.allow_restricted_default,
        allow_write=False,
    )
    count = service.export_directory(ctx, directory, include_restricted=include_restricted)
    typer.echo(f"Exported {count} notes to {directory}")
