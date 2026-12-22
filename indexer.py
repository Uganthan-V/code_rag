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
    REPOS,
    SKIP_DIRS,
    TABLE_NAME,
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
    repo_name: str,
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
                repo_name,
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
        cur.execute(
            f"DELETE FROM {TABLE_NAME} WHERE repo = %s AND file_path = %s;",
            (repo_name, rel_path),
        )
        if rows_to_insert:
            cur.executemany(
                f"""
                INSERT INTO {TABLE_NAME}
                    (repo, file_path, chunk_index, language, start_line, end_line, code, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector);
                """,
                rows_to_insert,
            )
        cur.execute(
            """
            INSERT INTO indexed_files (repo, file_path, sha256, language, chunk_count, updated_at)
            VALUES (%s, %s, %s, %s, %s, NOW())
            ON CONFLICT (repo, file_path) DO UPDATE SET
                sha256 = EXCLUDED.sha256,
                language = EXCLUDED.language,
                chunk_count = EXCLUDED.chunk_count,
                updated_at = NOW();
            """,
            (repo_name, rel_path, file_hash, language, len(rows_to_insert)),
        )
    conn.commit()
    return len(rows_to_insert)


def _resolve_target_repos(repo: str | None) -> dict[str, Path]:
    if not repo or repo in ("all", "*"):
        return dict(REPOS)
    if repo not in REPOS:
        raise ValueError(f"Unknown repo '{repo}'. Configured: {list(REPOS.keys())}")
    return {repo: REPOS[repo]}


def _match_repo_for_path(abs_path: Path) -> tuple[str, str] | None:
    resolved = abs_path.resolve()
    for repo_name, repo_root in REPOS.items():
        try:
            rel = resolved.relative_to(repo_root).as_posix()
            return repo_name, rel
        except ValueError:
            continue
    return None


async def sync_index_async(
    *,
    full: bool = False,
    quiet: bool = False,
    repo: str | None = None,
) -> dict[str, int | float]:
    """Incrementally sync one or all configured REPOS into pgvector."""
    t0 = time.perf_counter()
    target_repos = _resolve_target_repos(repo)

    scanned = 0
    added_or_updated = 0
    skipped = 0
    deleted = 0
    total_chunks = 0

    with get_connection() as conn:
        ensure_schema(conn)
        get_embedder()

        for repo_name, repo_root in target_repos.items():
            if not repo_root.exists():
                raise FileNotFoundError(f"Target repo not found: {repo_root}")

            files = iter_source_files(repo_root)
            rel_map: dict[str, Path] = {
                p.relative_to(repo_root).as_posix(): p for p in files
            }
            scanned += len(rel_map)

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT file_path, sha256 FROM indexed_files WHERE repo = %s;",
                    (repo_name,),
                )
                existing_hashes = {r["file_path"]: r["sha256"] for r in cur.fetchall()}

            # Prune deleted or newly-ignored files only within this repo
            stale_paths = set(existing_hashes.keys()) - set(rel_map.keys())
            if stale_paths:
                with conn.cursor() as cur:
                    cur.execute(
                        f"DELETE FROM {TABLE_NAME} WHERE repo = %s AND file_path = ANY(%s);",
                        (repo_name, list(stale_paths)),
                    )
                    cur.execute(
                        "DELETE FROM indexed_files WHERE repo = %s AND file_path = ANY(%s);",
                        (repo_name, list(stale_paths)),
                    )
                conn.commit()
                deleted += len(stale_paths)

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

                n_chunks = await _index_single_file(conn, repo_name, rel_path, abs_path, file_hash, text)
                added_or_updated += 1
                total_chunks += n_chunks

                if not quiet and (added_or_updated % 25 == 0 or i == total_files):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[{repo_name} {i}/{total_files}] updated={added_or_updated} "
                        f"skipped={skipped} chunks={total_chunks} ({elapsed:.1f}s)",
                        flush=True,
                    )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "scanned": scanned,
        "updated": added_or_updated,
        "skipped": skipped,
        "deleted": deleted,
        "chunks_written": total_chunks,
        "elapsed_sec": elapsed,
    }


def sync_index(
    *,
    full: bool = False,
    quiet: bool = False,
    repo: str | None = None,
) -> dict[str, int | float]:
    """Synchronous wrapper for sync_index_async with non-overlapping lock + pending_rerun."""
    global _pending_rerun
    if not _sync_lock.acquire(blocking=False):
        with _pending_lock:
            _pending_rerun = True
        return {"queued": 1}
    try:
        res = asyncio.run(sync_index_async(full=full, quiet=quiet, repo=repo))
        while True:
            with _pending_lock:
                if not _pending_rerun:
                    break
                _pending_rerun = False
                _pending_paths.clear()
            res = asyncio.run(sync_index_async(full=False, quiet=True, repo=repo))
        return res
    finally:
        _sync_lock.release()


async def sync_paths_async(changed_paths: list[Path] | set[Path]) -> dict[str, int | float]:
    """Fast path: only re-index or delete the specific paths reported by watchfiles."""
    t0 = time.perf_counter()
    by_repo: dict[str, dict[str, Path]] = {}
    for p in changed_paths:
        matched = _match_repo_for_path(Path(p))
        if matched:
            repo_name, rel = matched
            by_repo.setdefault(repo_name, {})[rel] = Path(p).resolve()

    if not by_repo:
        return {"scanned": 0, "updated": 0, "skipped": 0, "deleted": 0, "chunks_written": 0, "elapsed_sec": 0.0}

    scanned = 0
    updated = 0
    skipped = 0
    deleted = 0
    total_chunks = 0

    with get_connection() as conn:
        ensure_schema(conn)
        for repo_name, rel_map in by_repo.items():
            scanned += len(rel_map)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT file_path, sha256 FROM indexed_files WHERE repo = %s AND file_path = ANY(%s);",
                    (repo_name, list(rel_map.keys())),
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
                    cur.execute(
                        f"DELETE FROM {TABLE_NAME} WHERE repo = %s AND file_path = ANY(%s);",
                        (repo_name, to_delete),
                    )
                    cur.execute(
                        "DELETE FROM indexed_files WHERE repo = %s AND file_path = ANY(%s);",
                        (repo_name, to_delete),
                    )
                conn.commit()
                deleted += len(to_delete)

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
                    n_chunks = await _index_single_file(conn, repo_name, rel_path, abs_path, file_hash, text)
                    updated += 1
                    total_chunks += n_chunks

    return {
        "scanned": scanned,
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
            watch_roots = [p for p in REPOS.values() if p.exists()]
            print(f"Initial sync for { {k: str(v) for k, v in REPOS.items()} }...", flush=True)
            summary = sync_index()
            print(f"Initial sync done: {summary}", flush=True)
            print(f"Watching {[str(p) for p in watch_roots]} (debounce=2500ms)...", flush=True)

            for changes in watch(*watch_roots, watch_filter=_watch_filter, debounce=2500):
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
