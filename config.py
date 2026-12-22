"""Shared configuration for the standalone codebase-index project."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL: str = os.getenv(
    "COCOINDEX_DATABASE_URL",
    "postgres://postgres:postgres@localhost:5439/codebase_index",
)
_raw_repos = (
    os.getenv("REPO_PATHS")
    or os.getenv("REPO_PATH")
    or os.getenv("TARGET_REPO_PATH")
    or r"c:\dev\sourcing\livekit-airecruiter,c:\dev\sourcing\Built_site"
)
REPOS: dict[str, Path] = {}
for _entry in _raw_repos.split(","):
    _cleaned = _entry.strip()
    if _cleaned:
        _p = Path(_cleaned).resolve()
        REPOS[_p.name] = _p

DEFAULT_REPO_NAME: str = (
    "livekit-airecruiter" if "livekit-airecruiter" in REPOS else next(iter(REPOS))
)
TARGET_REPO_PATH: Path = REPOS[DEFAULT_REPO_NAME]
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))
TABLE_NAME: str = os.getenv("TABLE_NAME", "code_embeddings")
MCP_HOST: str = os.getenv("MCP_HOST", "127.0.0.1")
MCP_PORT: int = int(os.getenv("MCP_PORT", "8765"))

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1200"))
MIN_CHUNK_SIZE: int = int(os.getenv("MIN_CHUNK_SIZE", "150"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
MAX_FILE_BYTES: int = int(os.getenv("MAX_FILE_BYTES", str(512 * 1024)))

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".next",
        "dist",
        "build",
        "coverage",
        ".turbo",
    }
)

# Index source code, SQL migrations, scripts, and docs; skip bulk JSON fixtures/logs/dbs.
INDEX_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".sql",
        ".md",
        ".sh",
        ".ps1",
        ".yml",
        ".yaml",
        ".toml",
    }
)
