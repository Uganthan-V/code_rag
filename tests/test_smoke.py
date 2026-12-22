"""Smoke tests for Tree-sitter chunking, pgvector schema init, and MCP search retrieval."""

from __future__ import annotations

import asyncio

from cocoindex.ops.text import RecursiveSplitter, detect_code_language

import db
import mcp_server


def test_treesitter_chunking() -> None:
    sample = (
        "def verify_webhook_signature(payload: bytes, secret: str) -> bool:\n"
        "    \"\"\"Verify HMAC-SHA256 webhook signature.\"\"\"\n"
        "    import hashlib, hmac\n"
        "    digest = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()\n"
        "    return bool(digest)\n"
    )
    lang = detect_code_language(filename="webhook.py")
    assert lang == "python"

    chunks = RecursiveSplitter().split(sample, chunk_size=500, min_chunk_size=10, language=lang)
    assert len(chunks) >= 1
    assert "verify_webhook_signature" in chunks[0].text
    assert chunks[0].start.line == 1


def test_schema_and_search_roundtrip() -> None:
    with db.get_connection() as conn:
        db.ensure_schema(conn)
        # Insert a deterministic 384-dim dummy vector for a synthetic non-test file
        vec = [0.0] * 384
        vec[0] = 1.0
        vec_literal = db._vector_literal(vec)

        with conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {db.TABLE_NAME}
                    (repo, file_path, chunk_index, language, start_line, end_line, code, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT (repo, file_path, chunk_index) DO UPDATE SET
                    code = EXCLUDED.code,
                    embedding = EXCLUDED.embedding;
                """,
                (
                    "smoke-repo",
                    "src/smoke_sample.py",
                    0,
                    "python",
                    1,
                    3,
                    "def smoke_helper():\n    return 'ok'\n",
                    vec_literal,
                ),
            )
        conn.commit()

        try:
            hits = db.search_chunks(vec, limit=4, path_prefix="src/smoke_sample.py", repo="smoke-repo")
            assert len(hits) == 1
            assert hits[0]["repo"] == "smoke-repo"
            assert hits[0]["file_path"] == "src/smoke_sample.py"
            assert hits[0]["similarity"] > 0.99

            chunks = mcp_server.get_file_chunks("src/smoke_sample.py", repo="smoke-repo")
            assert len(chunks) == 1
            assert "smoke_helper" in chunks[0]["code"]
        finally:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {db.TABLE_NAME} WHERE repo = %s AND file_path = %s;",
                    ("smoke-repo", "src/smoke_sample.py"),
                )
            conn.commit()


def test_mcp_tools_registered() -> None:
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in tools}
    assert {"search_code", "get_file_chunks", "index_status", "reindex_codebase"}.issubset(names)
