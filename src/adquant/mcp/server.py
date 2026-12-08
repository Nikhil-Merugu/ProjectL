from __future__ import annotations

from typing import Literal

from fastmcp import FastMCP

from adquant.config import Settings, get_settings


def create_mcp_server(settings: Settings | None = None) -> FastMCP:
    _ = settings or get_settings()
    mcp = FastMCP(
        name="adquant",
        instructions=(
            "Read-only advertising analytics and bid attribution server. "
            "Business tools are implemented in Phase 8."
        ),
    )

    @mcp.tool()
    def health_status() -> dict[str, str]:
        """Return MCP server bootstrap readiness status (Phase 2 placeholder)."""
        return {"status": "ready", "phase": "2"}

    return mcp


def run_mcp_server(
    transport: Literal["stdio", "http"] = "stdio",
    settings: Settings | None = None,
) -> None:
    cfg = settings or get_settings()
    server = create_mcp_server(cfg)
    if transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport="http", host=cfg.mcp_host, port=cfg.mcp_port)
