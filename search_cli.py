"""CLI for semantic code search against the standalone pgvector index."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from config import DEFAULT_REPO_NAME
from db import get_index_stats, search_chunks
from indexer import embed_text

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Semantic code search over an indexed repository (pgvector + SentenceTransformers)"
    )
    parser.add_argument("query", nargs="*", help="Natural language or code search query")
    parser.add_argument("-n", "--limit", type=int, default=4, help="Max results (default: 4)")
    parser.add_argument("-r", "--repo", default=DEFAULT_REPO_NAME, help=f"Repo name or 'all' (default: {DEFAULT_REPO_NAME})")
    parser.add_argument("-l", "--language", type=str, default=None, help="Filter by language (e.g. python, typescript, sql)")
    parser.add_argument("-p", "--path", dest="path_prefix", type=str, default=None, help="Filter by relative path prefix (e.g. backend/routers)")
    parser.add_argument("--include-tests", action="store_true", help="Include test files in search results")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output raw JSON")
    parser.add_argument("--stats", action="store_true", help="Print index statistics and exit")
    args = parser.parse_args()

    if args.stats:
        stats = get_index_stats(repo=args.repo)
        if args.as_json:
            print(json.dumps(stats, indent=2))
        else:
            console.print_json(data=stats)
        return

    query_text = " ".join(args.query).strip()
    if not query_text:
        parser.print_help()
        sys.exit(1)

    query_vec = asyncio.run(embed_text(query_text))
    results = search_chunks(
        query_vec,
        limit=args.limit,
        language=args.language,
        path_prefix=args.path_prefix,
        exclude_tests=not args.include_tests,
        repo=args.repo,
    )

    if args.as_json:
        print(json.dumps(results, indent=2))
        return

    if not results:
        console.print("[yellow]No matching chunks found.[/yellow]")
        return

    for idx, r in enumerate(results, start=1):
        lang = r.get("language") or "text"
        header = (
            f"[{idx}] {r['file_path']}:{r['start_line']}-{r['end_line']} "
            f"(lang={lang}, score={r['similarity']:.4f})"
        )
        syntax = Syntax(
            r["code"],
            lexer=lang if lang != "tsx" else "typescript",
            line_numbers=True,
            start_line=r["start_line"],
            word_wrap=True,
        )
        console.print(Panel(syntax, title=header, border_style="cyan"))


if __name__ == "__main__":
    main()
