"""Incremental codebase indexer using CocoIndex (Tree-sitter + SentenceTransformers) and pgvector."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psycopg
from cocoindex.ops.text import RecursiveSplitter, detect_code_language
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    INDEX_EXTENSIONS,
    MAX_FILE_BYTES,
    MIN_CHUNK_SIZE,
    SKIP_DIRS,
    TABLE_NAME,
    TARGET_REPO_PATH,
)
from db import (
    _vector_literal,
    ensure_schema,
    get_connection,
    get_index_stats,
    wait_for_db,
)

_splitter = RecursiveSplitter()

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
_embedder: SentenceTransformer | None = None
_sync_lock = threading.Lock()
_pending_lock = threading.Lock()
_pending_rerun = False
_pending_paths: set[Path] = set()


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


async def embed_text(text: str) -> Any:
    return await asyncio.to_thread(
        lambda: get_embedder().encode(text, normalize_embeddings=True, show_progress_bar=False)
    )


def _should_index_file(path: Path) -> bool:
    if path.suffix.lower() not in INDEX_EXTENSIONS:
        return False
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return False
    except OSError:
        return False
    return True


def iter_source_files(root: Path) -> list[Path]:
    """Walk `root` skipping ignored directories and non-code files."""
    results: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            p = Path(dirpath) / fname
            if _should_index_file(p):
                results.append(p)
    results.sort()
    return results


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def _index_single_file(
    conn: Any,
    rel_path: str,
    abs_path: Path,
    file_hash: str,
    text: str,
) -> int:
    language = detect_code_language(filename=abs_path.name)
    chunks = _splitter.split(
        text,
        chunk_size=CHUNK_SIZE,
        min_chunk_size=MIN_CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        language=language,
    )

    valid_chunks = [(idx, ch, ch.text.strip()) for idx, ch in enumerate(chunks) if ch.text.strip()]
    rows_to_insert: list[tuple[Any, ...]] = []
    if valid_chunks:
        embedder = get_embedder()
        texts = [chunk_text for _, _, chunk_text in valid_chunks]
        vectors = await asyncio.to_thread(
            lambda: embedder.encode(
                texts,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )
        rows_to_insert = [
            (
                rel_path,
                idx,
                language,
                int(ch.start.line),
                int(ch.end.line),
                chunk_text,
                _vector_literal(vec),
            )
            for (idx, ch, chunk_text), vec in zip(valid_chunks, vectors)
        ]

    with conn.cursor() as cur:
        cur.execute(f"DELETE FROM {TABLE_NAME} WHERE file_path = %s;", (rel_path,))
        if rows_to_insert:
            cur.executemany(
                f"""
                INSERT INTO {TABLE_NAME}
                    (file_path, chunk_index, language, start_line, end_line, code, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s::vector);
                """,
                rows_to_insert,
            )
        cur.execute(
            """
            INSERT INTO indexed_files (file_path, sha256, language, chunk_count, updated_at)
            VALUES (%s, %s, %s, %s, NOW())
            ON CONFLICT (file_path) DO UPDATE SET
                sha256 = EXCLUDED.sha256,
                language = EXCLUDED.language,
                chunk_count = EXCLUDED.chunk_count,
                updated_at = NOW();
            """,
            (rel_path, file_hash, language, len(rows_to_insert)),
        )
    conn.commit()
    return len(rows_to_insert)


async def sync_index_async(*, full: bool = False, quiet: bool = False) -> dict[str, int | float]:
    """Incrementally sync TARGET_REPO_PATH into pgvector."""
    t0 = time.perf_counter()
    if not TARGET_REPO_PATH.exists():
        raise FileNotFoundError(f"Target repo not found: {TARGET_REPO_PATH}")

    files = iter_source_files(TARGET_REPO_PATH)
    rel_map: dict[str, Path] = {
        p.relative_to(TARGET_REPO_PATH).as_posix(): p for p in files
    }

    added_or_updated = 0
    skipped = 0
    deleted = 0
    total_chunks = 0

    with get_connection() as conn:
        ensure_schema(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT file_path, sha256 FROM indexed_files;")
            existing_hashes = {r["file_path"]: r["sha256"] for r in cur.fetchall()}

        # Prune deleted or newly-ignored files
        stale_paths = set(existing_hashes.keys()) - set(rel_map.keys())
        if stale_paths:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {TABLE_NAME} WHERE file_path = ANY(%s);",
                    (list(stale_paths),),
                )
                cur.execute(
                    "DELETE FROM indexed_files WHERE file_path = ANY(%s);",
                    (list(stale_paths),),
                )
            conn.commit()
            deleted = len(stale_paths)

        # Warm up embedder once before loop
        get_embedder()

        total_files = len(rel_map)
        for i, (rel_path, abs_path) in enumerate(rel_map.items(), start=1):
            try:
                raw = abs_path.read_bytes()
            except OSError:
                continue

            file_hash = _sha256_bytes(raw)
            if not full and existing_hashes.get(rel_path) == file_hash:
                skipped += 1
                continue

            text = raw.decode("utf-8", errors="ignore")
            if not text.strip():
                skipped += 1
                continue

            n_chunks = await _index_single_file(conn, rel_path, abs_path, file_hash, text)
            added_or_updated += 1
            total_chunks += n_chunks

            if not quiet and (added_or_updated % 25 == 0 or i == total_files):
                elapsed = time.perf_counter() - t0
                print(
                    f"[{i}/{total_files}] updated={added_or_updated} skipped={skipped} "
                    f"chunks={total_chunks} ({elapsed:.1f}s)",
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "scanned": len(rel_map),
        "updated": added_or_updated,
        "skipped": skipped,
        "deleted": deleted,
        "chunks_written": total_chunks,
        "elapsed_sec": elapsed,
    }


def sync_index(*, full: bool = False, quiet: bool = False) -> dict[str, int | float]:
    """Synchronous wrapper for sync_index_async with non-overlapping lock + pending_rerun."""
    global _pending_rerun
    if not _sync_lock.acquire(blocking=False):
        with _pending_lock:
            _pending_rerun = True
        return {"queued": 1}
    try:
        res = asyncio.run(sync_index_async(full=full, quiet=quiet))
        while True:
            with _pending_lock:
                if not _pending_rerun:
                    break
                _pending_rerun = False
                _pending_paths.clear()
            res = asyncio.run(sync_index_async(full=False, quiet=True))
        return res
    finally:
        _sync_lock.release()


async def sync_paths_async(changed_paths: list[Path] | set[Path]) -> dict[str, int | float]:
    """Fast path: only re-index or delete the specific paths reported by watchfiles."""
    t0 = time.perf_counter()
    unique_paths = {Path(p).resolve() for p in changed_paths}
    rel_map: dict[str, Path] = {}
    for p in unique_paths:
        try:
            rel = p.relative_to(TARGET_REPO_PATH).as_posix()
        except ValueError:
            continue
        rel_map[rel] = p

    if not rel_map:
        return {"scanned": 0, "updated": 0, "skipped": 0, "deleted": 0, "chunks_written": 0, "elapsed_sec": 0.0}

    updated = 0
    skipped = 0
    deleted = 0
    total_chunks = 0

    with get_connection() as conn:
        ensure_schema(conn)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_path, sha256 FROM indexed_files WHERE file_path = ANY(%s);",
                (list(rel_map.keys()),),
            )
            existing_hashes = {r["file_path"]: r["sha256"] for r in cur.fetchall()}

        to_delete: list[str] = []
        to_process: list[tuple[str, Path]] = []
        for rel_path, abs_path in rel_map.items():
            if not abs_path.exists() or not _should_index_file(abs_path):
                if rel_path in existing_hashes:
                    to_delete.append(rel_path)
                else:
                    skipped += 1
            else:
                to_process.append((rel_path, abs_path))

        if to_delete:
            with conn.cursor() as cur:
                cur.execute(f"DELETE FROM {TABLE_NAME} WHERE file_path = ANY(%s);", (to_delete,))
                cur.execute("DELETE FROM indexed_files WHERE file_path = ANY(%s);", (to_delete,))
            conn.commit()
            deleted = len(to_delete)

        if to_process:
            get_embedder()
            for rel_path, abs_path in to_process:
                try:
                    raw = abs_path.read_bytes()
                except OSError:
                    skipped += 1
                    continue
                file_hash = _sha256_bytes(raw)
                if existing_hashes.get(rel_path) == file_hash:
                    skipped += 1
                    continue
                text = raw.decode("utf-8", errors="ignore")
                if not text.strip():
                    skipped += 1
                    continue
                n_chunks = await _index_single_file(conn, rel_path, abs_path, file_hash, text)
                updated += 1
                total_chunks += n_chunks

    return {
        "scanned": len(rel_map),
        "updated": updated,
        "skipped": skipped,
        "deleted": deleted,
        "chunks_written": total_chunks,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def sync_paths(changed_paths: list[Path] | set[Path]) -> dict[str, int | float]:
    """Thread-safe fast-path sync with pending_rerun coalescing."""
    global _pending_rerun
    if not _sync_lock.acquire(blocking=False):
        with _pending_lock:
            _pending_rerun = True
            _pending_paths.update(Path(p) for p in changed_paths)
        return {"queued": 1}
    try:
        res = asyncio.run(sync_paths_async(changed_paths))
        while True:
            with _pending_lock:
                if not _pending_rerun:
                    break
                _pending_rerun = False
                queued = set(_pending_paths)
                _pending_paths.clear()
            if queued:
                res = asyncio.run(sync_paths_async(queued))
        return res
    finally:
        _sync_lock.release()


def watch_index() -> None:
    """Run an initial incremental sync and watch TARGET_REPO_PATH for changes."""
    from watchfiles import watch

    def _watch_filter(_change: Any, path_str: str) -> bool:
        p = Path(path_str)
        if any(part in SKIP_DIRS for part in p.parts):
            return False
        return p.suffix.lower() in INDEX_EXTENSIONS

    while True:
        try:
            wait_for_db()
            print(f"Initial sync for {TARGET_REPO_PATH}...", flush=True)
            summary = sync_index()
            print(f"Initial sync done: {summary}", flush=True)
            print(f"Watching {TARGET_REPO_PATH} for changes (debounce=2500ms)...", flush=True)

            for changes in watch(TARGET_REPO_PATH, watch_filter=_watch_filter, debounce=2500):
                changed_files = {Path(path_str) for _change, path_str in changes}
                print(f"Detected {len(changed_files)} changed file(s), syncing...", flush=True)
                if len(changed_files) > 50:
                    res = sync_index(quiet=True)
                else:
                    res = sync_paths(changed_files)
                print(f"Sync complete: {res}", flush=True)
        except KeyboardInterrupt:
            raise
        except (psycopg.Error, OSError, RuntimeError) as exc:
            print(f"Watcher error (retrying in 10s): {exc}", file=sys.stderr, flush=True)
            time.sleep(10)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index a codebase with CocoIndex Tree-sitter + SentenceTransformers into pgvector"
    )
    parser.add_argument("--full", action="store_true", help="Force re-index of all files")
    parser.add_argument("--watch", action="store_true", help="Watch repo and incrementally update")
    parser.add_argument("--stats", action="store_true", help="Show current index stats and exit")
    args = parser.parse_args()

    if args.stats:
        print(get_index_stats())
        return
    if args.watch:
        watch_index()
        return

    res = sync_index(full=args.full)
    print(f"Done: {res}")


if __name__ == "__main__":
    main()
