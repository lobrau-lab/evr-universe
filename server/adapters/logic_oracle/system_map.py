"""Self-maintaining SQLite + atomic JSON System Map for evr/logic-oracle.

Continuously indexes configured local workspaces (files, sizes, mtimes, extensions,
and top-level Python/Go/Markdown symbols) so the conditional engine can ground
path resolution, repo queries, and tool calls in live filesystem state.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_DB_PATH = Path.home() / ".evr" / "system_map.db"
DEFAULT_JSON_PATH = Path.home() / ".evr" / "system_map.json"

DEFAULT_ROOTS: Tuple_Str = (
    "/Users/tk/projects/Nova-Claw",
    "/Users/tk/projects/evr-universe",
)

SKIP_DIRS = frozenset({
    ".git", "__pycache__", "node_modules", "venv", ".venv", "dist", "build",
    ".mypy_cache", ".pytest_cache", ".DS_Store",
})
SYMBOL_EXTS = frozenset({".py", ".go", ".md", ".swift", ".sh", ".json"})


def _extract_symbols(path: Path, max_symbols: int = 24) -> List[str]:
    if path.suffix.lower() not in SYMBOL_EXTS:
        return []
    try:
        if path.stat().st_size > 256_000:
            return []
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    syms: List[str] = []
    ext = path.suffix.lower()
    if ext == ".py":
        for m in re.finditer(r"^(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)|^([A-Z_]{3,})\s*(?::|=)", text, re.M):
            sym = m.group(1) or m.group(2)
            if sym and sym not in syms:
                syms.append(sym)
    elif ext == ".go":
        for m in re.finditer(r"^(?:func(?:\s*\([^)]*\))?\s+|type\s+)([A-Za-z_][A-Za-z0-9_]*)", text, re.M):
            sym = m.group(1)
            if sym and sym not in syms:
                syms.append(sym)
    elif ext == ".md":
        for m in re.finditer(r"^#{1,3}\s+(.{2,60})$", text, re.M):
            sym = m.group(1).strip()
            if sym and sym not in syms:
                syms.append(sym)
    return syms[:max_symbols]


class SystemMap:
    """Versioned SQLite WAL + JSON system map queried and updated by the rule engine."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        json_path: Optional[Path] = None,
        roots: Optional[Sequence[str]] = None,
    ):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.json_path = Path(json_path) if json_path is not None else DEFAULT_JSON_PATH
        self.roots = [str(Path(r).expanduser()) for r in (roots if roots is not None else DEFAULT_ROOTS)]
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS files (
                    path TEXT PRIMARY KEY,
                    root TEXT NOT NULL,
                    name TEXT NOT NULL,
                    ext TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    mtime REAL NOT NULL,
                    symbols_json TEXT DEFAULT '[]',
                    indexed_at REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_files_name ON files(name)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def refresh(self, *, max_files_per_root: int = 2500, export_json: bool = True) -> Dict[str, Any]:
        """Incrementally scan configured roots, updating changed files and pruning deleted ones."""
        t0 = time.perf_counter()
        seen_paths: set[str] = set()
        updated = 0
        scanned = 0

        with closing(self._connect()) as conn:
            existing = {
                row[0]: row[1]
                for row in conn.execute("SELECT path, mtime FROM files").fetchall()
            }
            now = time.time()
            for root_str in self.roots:
                root = Path(root_str)
                if not root.exists():
                    continue
                count = 0
                for dirpath, dirnames, filenames in os.walk(root):
                    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
                    for fname in filenames:
                        if fname.startswith("."):
                            continue
                        fpath = Path(dirpath) / fname
                        fstr = str(fpath)
                        seen_paths.add(fstr)
                        scanned += 1
                        count += 1
                        try:
                            st = fpath.stat()
                        except OSError:
                            continue
                        if existing.get(fstr) != st.st_mtime:
                            syms = _extract_symbols(fpath)
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO files
                                (path, root, name, ext, size, mtime, symbols_json, indexed_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (fstr, root_str, fname, fpath.suffix.lower(), st.st_size, st.st_mtime, json.dumps(syms), now),
                            )
                            updated += 1
                        if count >= max_files_per_root:
                            break
                    if count >= max_files_per_root:
                        break

            # Prune removed files
            stale = [p for p in existing if p not in seen_paths]
            if stale:
                conn.executemany("DELETE FROM files WHERE path = ?", [(p,) for p in stale])

            version = int((conn.execute("SELECT value FROM meta WHERE key='version'").fetchone() or ("0",))[0]) + 1
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('version', ?)", (str(version),))
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('last_refresh', ?)", (str(now),))
            conn.commit()

        summary = self.summary()
        summary["updated"] = updated
        summary["pruned"] = len(stale) if "stale" in locals() else 0
        summary["refresh_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if export_json:
            self._export_atomic_json(summary)
        return summary

    def record_path(self, path_str: str) -> None:
        """Update a single file entry immediately after a tool creates/edits/deletes it."""
        p = Path(path_str).expanduser()
        fstr = str(p)
        with closing(self._connect()) as conn:
            if not p.exists():
                conn.execute("DELETE FROM files WHERE path = ?", (fstr,))
            elif p.is_file():
                try:
                    st = p.stat()
                    syms = _extract_symbols(p)
                    root = next((r for r in self.roots if fstr.startswith(r)), str(p.parent))
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO files
                        (path, root, name, ext, size, mtime, symbols_json, indexed_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (fstr, root, p.name, p.suffix.lower(), st.st_size, st.st_mtime, json.dumps(syms), time.time()),
                    )
                except OSError:
                    pass
            conn.commit()

    def find_files(self, query: str, *, limit: int = 8) -> List[Dict[str, Any]]:
        """Find files matching filename, path fragment, or indexed symbol."""
        q = (query or "").strip().lower()
        if not q:
            return []
        like = f"%{q}%"
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT path, name, ext, size, symbols_json
                FROM files
                WHERE lower(name) LIKE ? OR lower(path) LIKE ? OR lower(symbols_json) LIKE ?
                ORDER BY (lower(name) = ?) DESC, length(path) ASC
                LIMIT ?
                """,
                (like, like, like, q, limit),
            ).fetchall()
        out = []
        for r in rows:
            try:
                syms = json.loads(r[4] or "[]")
            except Exception:
                syms = []
            out.append({"path": r[0], "name": r[1], "ext": r[2], "size": r[3], "symbols": syms[:8]})
        return out

    def summary(self) -> Dict[str, Any]:
        with closing(self._connect()) as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            by_ext = dict(
                conn.execute(
                    "SELECT ext, COUNT(*) FROM files GROUP BY ext ORDER BY COUNT(*) DESC LIMIT 8"
                ).fetchall()
            )
            by_root = dict(
                conn.execute("SELECT root, COUNT(*) FROM files GROUP BY root").fetchall()
            )
            ver = int((conn.execute("SELECT value FROM meta WHERE key='version'").fetchone() or ("0",))[0])
        return {
            "version": ver,
            "total_files": total,
            "by_root": by_root,
            "top_extensions": by_ext,
            "db_path": str(self.db_path),
        }

    def _export_atomic_json(self, summary: Dict[str, Any]) -> None:
        try:
            self.json_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.json_path.parent), prefix=".sysmap-")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(summary, fh, indent=2)
                os.replace(tmp, self.json_path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        except OSError:
            pass
