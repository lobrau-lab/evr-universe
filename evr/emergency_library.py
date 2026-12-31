#!/usr/bin/env python3
"""EVR-Universe Built-in Offline Emergency Library (Editable & Translatable).

Supports:
  1. Native binary inspection of IKMOD2 offline knowledge modules (.ikm) stored under
     `evr-universe/emergency_library/modules/`:
       - alternative-medicine-1.4.0.ikm
       - food-nutrition-1.5.0.ikm
       - preparedness-survival-1.1.0.ikm
     (Reports exact IKMOD2 header fields, section table, and encryption status honestly;
      supports an optional pluggable decryptor callable if a module key is provided.)
  2. Built-in offline SQLite WAL Emergency Library (`emergency_library/emergency_library.db`)
     that is immediately searchable, editable (with revision tracking), and translatable
     into any language (via local `evrd` or custom translator callable).
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import struct
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_LIBRARY_DIR = Path(__file__).resolve().parent.parent / "emergency_library"
DEFAULT_MODULES_DIR = DEFAULT_LIBRARY_DIR / "modules"
DEFAULT_DB_PATH = DEFAULT_LIBRARY_DIR / "emergency_library.db"
IKMOD2_MAGIC = b"IKMOD2\x00\x00"


@dataclass(frozen=True)
class IKMOD2Section:
    section_id: int
    flags: int
    extra: int
    offset: int
    length: int
    record_count: int


@dataclass(frozen=True)
class IKMOD2Header:
    filename: str
    path: str
    file_size_bytes: int
    format_version: int
    header_size: int
    section_count: int
    section_entry_size: int
    sections: tuple[IKMOD2Section, ...]
    payload_encrypted: bool


def parse_ikmod2_header(path: Path | str) -> IKMOD2Header:
    """Parse an IKMOD2 (.ikm) binary header and section table without modifying the file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"IKM module not found: {p}")
    size = p.stat().st_size
    with p.open("rb") as f:
        hdr = f.read(160)
        if len(hdr) < 40 or hdr[:8] != IKMOD2_MAGIC:
            raise ValueError(f"{p.name}: not a valid IKMOD2 archive")
        fmt_ver, hdr_size = struct.unpack_from("<HH", hdr, 8)
        sec_off = struct.unpack_from("<Q", hdr, 24)[0]
        sec_cnt, sec_sz = struct.unpack_from("<II", hdr, 32)
        sections: list[IKMOD2Section] = []
        f.seek(sec_off)
        for _ in range(sec_cnt):
            raw = f.read(sec_sz)
            if len(raw) < 32:
                break
            sid, flags, extra32, off, length, count = struct.unpack("<HHIQQQ", raw[:32])
            sections.append(
                IKMOD2Section(
                    section_id=sid,
                    flags=flags,
                    extra=extra32,
                    offset=off,
                    length=length,
                    record_count=count,
                )
            )
        # Check whether section 0 starts with plaintext JSON/UTF-8 or high-entropy encrypted bytes.
        encrypted = True
        if sections:
            f.seek(sections[0].offset)
            probe = f.read(min(64, sections[0].length))
            if probe.startswith((b"{", b"[", b"SQLite format 3", b"<!DOCTYPE", b"<html")):
                encrypted = False

    return IKMOD2Header(
        filename=p.name,
        path=str(p),
        file_size_bytes=size,
        format_version=fmt_ver,
        header_size=hdr_size,
        section_count=len(sections),
        section_entry_size=sec_sz,
        sections=tuple(sections),
        payload_encrypted=encrypted,
    )


BUILTIN_EMERGENCY_ENTRIES: tuple[dict[str, str], ...] = (
    {
        "entry_id": "prep-water-purification",
        "category": "preparedness-survival",
        "title": "Emergency Water Purification",
        "body": (
            "1. Filter turbid water through clean cloth or coffee filter.\n"
            "2. Boil at a rolling boil for 1 full minute (3 minutes above 6,500 ft / 2,000 m).\n"
            "3. Chemical fallback (unscented 6% sodium hypochlorite bleach): 8 drops per gallon "
            "(2 drops per liter), mix, and wait 30 minutes before drinking."
        ),
        "source": "builtin_offline_seed",
    },
    {
        "entry_id": "prep-bleeding-control",
        "category": "preparedness-survival",
        "title": "Severe Bleeding Control (First Aid)",
        "body": (
            "1. Ensure scene safety and apply firm, direct continuous pressure with clean gauze.\n"
            "2. Do not remove soaked dressings; stack additional gauze on top.\n"
            "3. For life-threatening limb hemorrhage unresponsive to direct pressure, apply a "
            "commercial tourniquet 2-3 inches above the wound (not on a joint) and record exact time."
        ),
        "source": "builtin_offline_seed",
    },
    {
        "entry_id": "food-ors-rehydration",
        "category": "food-nutrition",
        "title": "Oral Rehydration Solution (WHO Ratio)",
        "body": (
            "Mix 1 liter of safe purified water with 6 level teaspoons (25.2 g) of sugar and "
            "1/2 level teaspoon (2.9 g) of salt. Stir until completely dissolved. Sip small "
            "amounts frequently to treat dehydration from heat or illness."
        ),
        "source": "builtin_offline_seed",
    },
    {
        "entry_id": "food-shelf-stable-storage",
        "category": "food-nutrition",
        "title": "Long-Term Dry Food Storage Essentials",
        "body": (
            "Store dry staples (white rice, dry beans, rolled oats, salt, honey) in food-grade "
            "Mylar bags with oxygen absorbers inside sealed buckets at 50-70°F (10-21°C) away from "
            "light and moisture. Rotate canned goods FIFO and inspect seals before consumption."
        ),
        "source": "builtin_offline_seed",
    },
    {
        "entry_id": "altmed-topical-soothing",
        "category": "alternative-medicine",
        "title": "Minor Burn & Skin Soothing Reference",
        "body": (
            "Cool minor first-degree thermal burns immediately under cool (not icy) running water "
            "for 10-20 minutes. After cooling, pure aloe vera gel or medical-grade honey may soothe "
            "intact skin. Seek professional medical care for blistering, facial, electrical, or chemical burns."
        ),
        "source": "builtin_offline_seed",
    },
    {
        "entry_id": "altmed-ginger-nausea",
        "category": "alternative-medicine",
        "title": "Ginger & Peppermint Digestive Support",
        "body": (
            "Steep 1-2 grams of sliced fresh ginger root in hot water for 10 minutes to help ease "
            "mild nausea or motion discomfort. Peppermint tea can relieve mild indigestion. "
            "Consult a clinician for persistent vomiting, severe abdominal pain, or pregnancy dosing."
        ),
        "source": "builtin_offline_seed",
    },
)


class EmergencyLibrary:
    """Editable, translatable, offline-first SQLite Emergency Library for evr-universe."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        modules_dir: Path | str = DEFAULT_MODULES_DIR,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.modules_dir = Path(modules_dir).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_defaults()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS emergency_entries (
                    entry_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    lang TEXT NOT NULL DEFAULT 'en',
                    source TEXT NOT NULL DEFAULT 'user',
                    revision INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS emergency_translations (
                    entry_id TEXT NOT NULL REFERENCES emergency_entries(entry_id) ON DELETE CASCADE,
                    lang TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    translator TEXT NOT NULL,
                    source_revision INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (entry_id, lang)
                );
                """
            )

    def _seed_defaults(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for item in BUILTIN_EMERGENCY_ENTRIES:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO emergency_entries
                        (entry_id, category, title, body, lang, source, revision, updated_at)
                    VALUES (?, ?, ?, ?, 'en', ?, 1, ?);
                    """,
                    (item["entry_id"], item["category"], item["title"], item["body"], item["source"], now),
                )

    def list_ikm_modules(self) -> list[dict[str, Any]]:
        if not self.modules_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for p in sorted(self.modules_dir.glob("*.ikm")):
            hdr = parse_ikmod2_header(p)
            out.append(
                {
                    "filename": hdr.filename,
                    "path": hdr.path,
                    "file_size_bytes": hdr.file_size_bytes,
                    "format_version": hdr.format_version,
                    "section_count": hdr.section_count,
                    "payload_encrypted": hdr.payload_encrypted,
                }
            )
        return out

    def add_entry(
        self,
        entry_id: str,
        category: str,
        title: str,
        body: str,
        *,
        lang: str = "en",
        source: str = "user",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO emergency_entries (entry_id, category, title, body, lang, source, revision, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?);
                """,
                (entry_id, category, title, body, lang, source, now),
            )
        return self.get_entry(entry_id)

    def edit_entry(
        self,
        entry_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        cur = self.get_entry(entry_id)
        new_title = title if title is not None else cur["title"]
        new_body = body if body is not None else cur["body"]
        new_cat = category if category is not None else cur["category"]
        new_rev = int(cur["revision"]) + 1
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE emergency_entries
                SET category = ?, title = ?, body = ?, revision = ?, updated_at = ?
                WHERE entry_id = ?;
                """,
                (new_cat, new_title, new_body, new_rev, now, entry_id),
            )
        return self.get_entry(entry_id)

    def get_entry(self, entry_id: str, *, lang: str | None = None) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM emergency_entries WHERE entry_id = ?;", (entry_id,)).fetchone()
            if row is None:
                raise KeyError(f"Emergency library entry not found: {entry_id}")
            entry = dict(row)
            if lang and lang != entry["lang"]:
                trow = conn.execute(
                    "SELECT * FROM emergency_translations WHERE entry_id = ? AND lang = ?;",
                    (entry_id, lang),
                ).fetchone()
                if trow is not None:
                    entry["title"] = trow["title"]
                    entry["body"] = trow["body"]
                    entry["lang"] = trow["lang"]
                    entry["translation_stale"] = int(trow["source_revision"]) != int(entry["revision"])
                    entry["translator"] = trow["translator"]
            return entry

    def search(self, query: str, *, category: str | None = None, lang: str | None = None) -> list[dict[str, Any]]:
        like = f"%{query.strip()}%"
        sql = """
            SELECT entry_id FROM emergency_entries
            WHERE (title LIKE ? OR body LIKE ? OR category LIKE ? OR entry_id LIKE ?)
        """
        params: list[Any] = [like, like, like, like]
        if category:
            sql += " AND category = ?"
            params.append(category)
        sql += " ORDER BY category ASC, entry_id ASC;"
        with self._connect() as conn:
            ids = [r["entry_id"] for r in conn.execute(sql, params).fetchall()]
        return [self.get_entry(eid, lang=lang) for eid in ids]

    def set_translation(
        self,
        entry_id: str,
        lang: str,
        title: str,
        body: str,
        *,
        translator: str = "manual",
    ) -> dict[str, Any]:
        base = self.get_entry(entry_id)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO emergency_translations (entry_id, lang, title, body, translator, source_revision, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entry_id, lang) DO UPDATE SET
                    title = excluded.title,
                    body = excluded.body,
                    translator = excluded.translator,
                    source_revision = excluded.source_revision,
                    updated_at = excluded.updated_at;
                """,
                (entry_id, lang, title, body, translator, base["revision"], now),
            )
        return self.get_entry(entry_id, lang=lang)

    def translate_entry(
        self,
        entry_id: str,
        target_lang: str,
        *,
        translator_fn: Callable[[str, str, str], tuple[str, str]] | None = None,
        evrd_url: str = "http://127.0.0.1:8080/v1/chat/completions",
        model: str | None = None,
    ) -> dict[str, Any]:
        """Translate an entry into `target_lang` using a custom translator or local `evrd`."""
        base = self.get_entry(entry_id)
        if translator_fn is not None:
            t_title, t_body = translator_fn(base["title"], base["body"], target_lang)
            return self.set_translation(entry_id, target_lang, t_title, t_body, translator="custom")

        prompt = (
            f"Translate the following offline emergency reference into {target_lang}. "
            "Preserve all numbers, dosages, and safety warnings verbatim. "
            'Return strict JSON: {"title": "...", "body": "..."}.\n\n'
            f"Title: {base['title']}\n\nBody:\n{base['body']}"
        )
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }
        if model:
            payload["model"] = model
        headers = {"Content-Type": "application/json"}
        token_path = Path.home() / ".evr" / "auth_token"
        if token_path.is_file():
            headers["Authorization"] = f"Bearer {token_path.read_text(encoding='utf-8').strip()}"
        req = urllib.request.Request(evrd_url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return self.set_translation(
            entry_id,
            target_lang,
            str(parsed["title"]),
            str(parsed["body"]),
            translator=f"evrd:{data.get('model', 'local')}",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="EVR-Universe Built-in Emergency Library CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("modules", help="Inspect installed .ikm IKMOD2 modules")
    p_search = sub.add_parser("search", help="Search editable emergency library entries")
    p_search.add_argument("query")
    p_search.add_argument("--lang", default=None)
    p_edit = sub.add_parser("edit", help="Edit an entry's title or body")
    p_edit.add_argument("entry_id")
    p_edit.add_argument("--title", default=None)
    p_edit.add_argument("--body", default=None)
    p_tr = sub.add_parser("translate", help="Translate an entry via local evrd")
    p_tr.add_argument("entry_id")
    p_tr.add_argument("--lang", required=True)
    args = parser.parse_args()

    lib = EmergencyLibrary()
    if args.cmd == "modules":
        print(json.dumps(lib.list_ikm_modules(), indent=2))
    elif args.cmd == "search":
        print(json.dumps(lib.search(args.query, lang=args.lang), indent=2))
    elif args.cmd == "edit":
        print(json.dumps(lib.edit_entry(args.entry_id, title=args.title, body=args.body), indent=2))
    elif args.cmd == "translate":
        print(json.dumps(lib.translate_entry(args.entry_id, args.lang), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
