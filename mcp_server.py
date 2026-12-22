"""FastMCP server exposing semantic code search over livekit-airecruiter."""

from __future__ import annotations

import os
import sys
from typing import Any

# Ensure Windows consoles never crash on Unicode characters (e.g. -> / \u2192) in code chunks
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Ensure HuggingFace/transformers progress bars never pollute stdio MCP transport
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastmcp import FastMCP

from config import DEFAULT_REPO_NAME, MCP_HOST, MCP_PORT, REPOS
from db import get_file_chunks as db_get_file_chunks
from db import get_index_stats, search_chunks, wait_for_db
from indexer import embed_text, get_embedder, sync_index_async

mcp = FastMCP(
    name="code-rag",
    instructions=(
        "Semantic code search over local repositories indexed with "
        "CocoIndex Tree-sitter, SentenceTransformers, and pgvector."
    ),
)


@mcp.tool
async def search_code(
    query: str,
    limit: int = 4,
    language: str | None = None,
    path_prefix: str | None = None,
    exclude_tests: bool = True,
    repo: str = DEFAULT_REPO_NAME,
) -> list[dict[str, Any]]:
    """Search an indexed repository semantically.

    Args:
        query: Natural language description or code concept to search for.
        limit: Maximum number of chunks to return (1-50, default 4).
        language: Optional language filter (e.g. 'python', 'typescript', 'tsx', 'sql', 'markdown').
        path_prefix: Optional relative path prefix filter (e.g. 'backend/routers', 'components').
        exclude_tests: Exclude test files and test directories (default True). Set False to include tests.
        repo: Repository name to search (default 'livekit-airecruiter', or 'all' for all repos).
    """
    query_vec = await embed_text(query)
    return search_chunks(
        query_vec,
        limit=limit,
        language=language,
        path_prefix=path_prefix,
        exclude_tests=exclude_tests,
        repo=repo,
    )


@mcp.tool
def get_file_chunks(
    file_path: str,
    repo: str = DEFAULT_REPO_NAME,
) -> list[dict[str, Any]]:
    """Return all indexed Tree-sitter chunks for a specific relative file path.

    Args:
        file_path: Relative path from repo root (e.g. 'backend/routers/interviews/bulk.py').
        repo: Repository name (default 'livekit-airecruiter').
    """
    return db_get_file_chunks(file_path, repo=repo)


@mcp.tool
def index_status(repo: str = DEFAULT_REPO_NAME) -> dict[str, Any]:
    """Return current index statistics for a repo (or 'all' for all configured repos)."""
    stats = get_index_stats(repo=repo)
    stats["configured_repos"] = {k: str(v) for k, v in REPOS.items()}
    return stats


@mcp.tool
async def reindex_codebase(
    full: bool = False,
    repo: str = DEFAULT_REPO_NAME,
) -> dict[str, int | float]:
    """Incrementally sync the index with the latest files on disk.

    Args:
        full: If True, re-embed all files even if unchanged.
        repo: Repository name to sync (default 'livekit-airecruiter', or 'all' for all repos).
    """
    return await sync_index_async(full=full, quiet=True, repo=repo)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FastMCP server for codebase-index")
    parser.add_argument("--http", action="store_true", help="Run Streamable HTTP MCP server instead of stdio")
    parser.add_argument("--host", default=MCP_HOST, help=f"HTTP bind host (default: {MCP_HOST})")
    parser.add_argument("--port", type=int, default=MCP_PORT, help=f"HTTP bind port (default: {MCP_PORT})")
    args = parser.parse_args()

    if args.http:
        # Wait for pgvector (e.g. Docker Desktop starting after reboot) & preload model
        wait_for_db()
        get_embedder()
        mcp.run(transport="http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")
