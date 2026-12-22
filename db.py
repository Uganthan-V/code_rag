"""PostgreSQL + pgvector storage and query helpers."""

from __future__ import annotations

import time
from typing import Any

import psycopg
from psycopg.rows import dict_row

from config import DATABASE_URL, DEFAULT_REPO_NAME, EMBEDDING_DIM, TABLE_NAME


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
    """Create/migrate pgvector extension, tables, and indexes idempotently."""
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS indexed_files (
                repo TEXT NOT NULL DEFAULT 'livekit-airecruiter',
                file_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                language TEXT,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (repo, file_path)
            );
            """
        )
        cur.execute(
            "ALTER TABLE indexed_files ADD COLUMN IF NOT EXISTS repo TEXT NOT NULL DEFAULT 'livekit-airecruiter';"
        )
        # Migrate legacy single-column PK (file_path) -> (repo, file_path)
        cur.execute(
            """
            SELECT array_length(i.indkey, 1) AS key_len
            FROM pg_index i
            JOIN pg_class c ON c.oid = i.indrelid
            WHERE c.relname = 'indexed_files' AND i.indisprimary;
            """
        )
        pk_row = cur.fetchone()
        if pk_row and pk_row["key_len"] == 1:
            cur.execute("ALTER TABLE indexed_files DROP CONSTRAINT indexed_files_pkey;")
            cur.execute("ALTER TABLE indexed_files ADD PRIMARY KEY (repo, file_path);")

        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                id BIGSERIAL PRIMARY KEY,
                repo TEXT NOT NULL DEFAULT 'livekit-airecruiter',
                file_path TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                language TEXT,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                code TEXT NOT NULL,
                embedding vector({EMBEDDING_DIM}) NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (repo, file_path, chunk_index)
            );
            """
        )
        cur.execute(
            f"ALTER TABLE {TABLE_NAME} ADD COLUMN IF NOT EXISTS repo TEXT NOT NULL DEFAULT 'livekit-airecruiter';"
        )
        # Migrate legacy UNIQUE(file_path, chunk_index) -> UNIQUE(repo, file_path, chunk_index)
        old_uq = f"{TABLE_NAME}_file_path_chunk_index_key"
        new_uq = f"{TABLE_NAME}_repo_file_path_chunk_index_key"
        cur.execute(
            "SELECT 1 FROM pg_constraint WHERE conname = %s;",
            (old_uq,),
        )
        if cur.fetchone():
            cur.execute(f"ALTER TABLE {TABLE_NAME} DROP CONSTRAINT {old_uq};")
        cur.execute(
            "SELECT 1 FROM pg_constraint WHERE conname = %s;",
            (new_uq,),
        )
        if not cur.fetchone():
            cur.execute(
                f"ALTER TABLE {TABLE_NAME} ADD CONSTRAINT {new_uq} UNIQUE (repo, file_path, chunk_index);"
            )

        cur.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_repo_file_path
            ON {TABLE_NAME} (repo, file_path);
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
    repo: str | None = DEFAULT_REPO_NAME,
) -> list[dict[str, Any]]:
    """Run cosine-similarity search against pgvector with optional filters."""
    vec_str = _vector_literal(query_embedding)
    conditions: list[str] = []
    params: list[Any] = [vec_str]

    if repo and repo not in ("all", "*"):
        conditions.append("repo = %s")
        params.append(repo)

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
            repo,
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


def get_file_chunks(
    file_path: str,
    *,
    repo: str = DEFAULT_REPO_NAME,
) -> list[dict[str, Any]]:
    """Return all indexed chunks for a given relative file path."""
    norm = file_path.replace("\\", "/").lstrip("/")
    sql = f"""
        SELECT repo, file_path, chunk_index, language, start_line, end_line, code
        FROM {TABLE_NAME}
        WHERE repo = %s AND file_path = %s
        ORDER BY chunk_index ASC;
    """
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(sql, (repo, norm))
        return cur.fetchall()


def get_index_stats(*, repo: str | None = DEFAULT_REPO_NAME) -> dict[str, Any]:
    """Return summary stats for the requested repo (or all repos when repo='all')."""
    scoped = bool(repo and repo not in ("all", "*"))
    where_sql = "WHERE repo = %s" if scoped else ""
    where_params: tuple[Any, ...] = (repo,) if scoped else ()

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                COUNT(*) AS file_count,
                COALESCE(SUM(chunk_count), 0) AS chunk_count,
                MAX(updated_at) AS last_updated
            FROM indexed_files
            {where_sql};
            """,
            where_params,
        )
        summary = cur.fetchone() or {}
        cur.execute(
            f"""
            SELECT COALESCE(language, 'unknown') AS language, COUNT(*) AS files, SUM(chunk_count) AS chunks
            FROM indexed_files
            {where_sql}
            GROUP BY COALESCE(language, 'unknown')
            ORDER BY chunks DESC;
            """,
            where_params,
        )
        by_lang = cur.fetchall()
        cur.execute(
            """
            SELECT repo, COUNT(*) AS files, COALESCE(SUM(chunk_count), 0) AS chunks
            FROM indexed_files
            GROUP BY repo
            ORDER BY repo ASC;
            """
        )
        by_repo = cur.fetchall()
        return {
            "repo": repo or "all",
            "file_count": int(summary.get("file_count") or 0),
            "chunk_count": int(summary.get("chunk_count") or 0),
            "last_updated": summary["last_updated"].isoformat() if summary.get("last_updated") else None,
            "languages": [
                {"language": r["language"], "files": int(r["files"]), "chunks": int(r["chunks"] or 0)}
                for r in by_lang
            ],
            "repos": {
                r["repo"]: {"files": int(r["files"]), "chunks": int(r["chunks"] or 0)}
                for r in by_repo
            },
        }
