"""PostgreSQL + pgvector storage and query helpers."""

from __future__ import annotations

import time
from typing import Any

import psycopg
from psycopg.rows import dict_row

from config import DATABASE_URL, EMBEDDING_DIM, TABLE_NAME


def _vector_literal(vec: list[float] | Any) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def get_connection() -> psycopg.Connection[dict[str, Any]]:
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


def wait_for_db(timeout_sec: int = 180, interval_sec: float = 3.0) -> None:
    """Block until PostgreSQL is accepting connections (e.g. after boot/wake)."""
    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                return
        except psycopg.Error as exc:
            last_err = exc
            time.sleep(interval_sec)
    raise RuntimeError(f"PostgreSQL not ready after {timeout_sec}s: {last_err}")


def ensure_schema(conn: psycopg.Connection[dict[str, Any]]) -> None:
    """Create pgvector extension, tables, and HNSW index if they do not exist."""
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS indexed_files (
                file_path TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                language TEXT,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                id BIGSERIAL PRIMARY KEY,
                file_path TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                language TEXT,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                code TEXT NOT NULL,
                embedding vector({EMBEDDING_DIM}) NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (file_path, chunk_index)
            );
            """
        )
        cur.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_file_path
            ON {TABLE_NAME} (file_path);
            """
        )
        cur.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_language
            ON {TABLE_NAME} (language);
            """
        )
        cur.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_embedding_hnsw
            ON {TABLE_NAME}
            USING hnsw (embedding vector_cosine_ops);
            """
        )
    conn.commit()


def search_chunks(
    query_embedding: list[float] | Any,
    *,
    limit: int = 4,
    language: str | None = None,
    path_prefix: str | None = None,
    exclude_tests: bool = True,
) -> list[dict[str, Any]]:
    """Run cosine-similarity search against pgvector with optional filters."""
    vec_str = _vector_literal(query_embedding)
    conditions: list[str] = []
    params: list[Any] = [vec_str]

    if exclude_tests:
        conditions.append("file_path !~* '(^|/)(tests?|__tests__|e2e)/'")
        conditions.append("file_path !~* '(^|/)test_[^/]+\\.py$'")
        conditions.append("file_path !~* '_test\\.py$'")
        conditions.append("file_path !~* '\\.(test|spec)\\.(ts|tsx|js|jsx)$'")

    if language:
        conditions.append("language = %s")
        params.append(language.strip().lower())
    if path_prefix:
        norm_prefix = path_prefix.replace("\\", "/").lstrip("/")
        conditions.append("file_path ILIKE %s")
        params.append(f"{norm_prefix}%")

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    params.extend([vec_str, max(1, min(limit, 50))])

    sql = f"""
        SELECT
            file_path,
            chunk_index,
            language,
            start_line,
            end_line,
            code,
            ROUND((1.0 - (embedding <=> %s::vector))::numeric, 4) AS similarity
        FROM {TABLE_NAME}
        {where_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
        for r in rows:
            r["similarity"] = float(r["similarity"])
        return rows


def get_file_chunks(file_path: str) -> list[dict[str, Any]]:
    """Return all indexed chunks for a given relative file path."""
    norm = file_path.replace("\\", "/").lstrip("/")
    sql = f"""
        SELECT file_path, chunk_index, language, start_line, end_line, code
        FROM {TABLE_NAME}
        WHERE file_path = %s
        ORDER BY chunk_index ASC;
    """
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, (norm,))
        return cur.fetchall()


def get_index_stats() -> dict[str, Any]:
    """Return summary stats for the indexed codebase."""
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*) AS file_count,
                COALESCE(SUM(chunk_count), 0) AS chunk_count,
                MAX(updated_at) AS last_updated
            FROM indexed_files;
            """
        )
        summary = cur.fetchone() or {}
        cur.execute(
            """
            SELECT COALESCE(language, 'unknown') AS language, COUNT(*) AS files, SUM(chunk_count) AS chunks
            FROM indexed_files
            GROUP BY COALESCE(language, 'unknown')
            ORDER BY chunks DESC;
            """
        )
        by_lang = cur.fetchall()
        return {
            "file_count": int(summary.get("file_count") or 0),
            "chunk_count": int(summary.get("chunk_count") or 0),
            "last_updated": summary["last_updated"].isoformat() if summary.get("last_updated") else None,
            "languages": [
                {"language": r["language"], "files": int(r["files"]), "chunks": int(r["chunks"] or 0)}
                for r in by_lang
            ],
        }
