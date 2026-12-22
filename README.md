# code-rag

Incremental semantic code search for AI coding agents and developers, built with **CocoIndex** (Tree-sitter AST chunking), **SentenceTransformers** (local embeddings), **PostgreSQL + pgvector**, a **Rich CLI**, and a **FastMCP** server.

## Architecture

- **Tree-sitter Chunking (`indexer.py`)**: Uses `cocoindex.ops.text.RecursiveSplitter` + `detect_code_language` to split source files along syntax boundaries with exact `start_line` / `end_line` ranges.
- **Local Embeddings**: Uses `BAAI/bge-small-en-v1.5` (384-dim, normalized cosine vectors) — no external API keys required.
- **PostgreSQL + pgvector (`db.py`)**: Stores file SHA-256 hashes (`indexed_files`) and vector chunks (`code_embeddings` with an HNSW cosine index) for fast incremental updates and sub-second queries.
- **Live Watcher**: `watchfiles` with `debounce=2500`ms, a fast-path `sync_paths()` for single/burst edits, and a `threading.Lock` + `pending_rerun` flag to prevent overlapping runs.
- **FastMCP Server (`mcp_server.py`)**: Exposes `search_code` (defaults: `limit=4`, `exclude_tests=True`), `get_file_chunks`, `index_status`, and `reindex_codebase` over `stdio` or Streamable HTTP.

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
# Edit .env and set REPO_PATH to the repository you want to index
```

### 2. Start PostgreSQL (`pgvector`)
```bash
docker compose up -d --wait
```

### 3. Install Dependencies (Python 3.11–3.12)
```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

### 4. Index & Watch
```bash
# Initial / incremental sync
.venv/Scripts/python.exe indexer.py

# Watch for file edits & branch switches (auto-syncs incrementally)
.venv/Scripts/python.exe indexer.py --watch

# Show index statistics
.venv/Scripts/python.exe indexer.py --stats
```

### 5. Search via CLI
```bash
.venv/Scripts/python.exe search_cli.py "authentication middleware"
.venv/Scripts/python.exe search_cli.py "webhook retry" -l python -p backend/ -n 5
.venv/Scripts/python.exe search_cli.py "webhook retry" --include-tests
```

## MCP Server Setup

### Option A: Streamable HTTP (shared background server)
```bash
.venv/Scripts/python.exe mcp_server.py --http --host 127.0.0.1 --port 8765
```
Register in your editor/agent MCP config:
```json
{
  "mcpServers": {
    "code-rag": {
      "url": "http://127.0.0.1:8765/mcp"
    }
  }
}
```

### Option B: Stdio (launched per editor session)
```json
{
  "mcpServers": {
    "code-rag": {
      "command": "/path/to/code_rag/.venv/Scripts/python.exe",
      "args": ["/path/to/code_rag/mcp_server.py"]
    }
  }
}
```

## Windows Auto-Start & Watchdog (Optional)

Run the installer once to register a Task Scheduler watchdog (`CodebaseIndexWatchdog`, runs at logon and every 5 minutes) plus a hidden Startup launcher so Postgres, the HTTP MCP server, and the file watcher stay up across reboots and sleep/wake:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install_watchdog.ps1
```

## Development & Tests

```bash
ruff check .
pytest -v
```
