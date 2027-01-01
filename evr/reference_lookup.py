#!/usr/bin/env python3
"""Unified EVR Reference Lookup & Fuzzy Spelling Predictor.

Shared across NOVA (Swift), Nova-Claw (Python), and Spark (Rust):
  - /define <word> [--dict <name>]  : macOS DictionaryServices (all or specific dictionary)
  - /thesaurus <word>               : macOS Oxford American Writer's Thesaurus
  - /webster <word>                 : Offline Webster's 1913 Unabridged (with macOS fallback)
  - /wiki <term>                    : Wikipedia REST summary
  - suggest <partial_or_misspelled> : Fast prefix + fuzzy edit-distance spelling predictions
                                      ("look up a word before you know how to spell it")
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import ctypes
from ctypes import Structure, c_char_p, c_int, c_long, c_void_p
import difflib
import html
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

_K_CF_STRING_ENCODING_UTF8 = 0x08000100
DEFAULT_WEBSTER_PATH = Path(
    os.environ.get("EVR_WEBSTER_PATH", str(Path.home() / ".evr" / "dictionaries" / "webster_1913.json"))
)
WEBSTER_1913_URL = (
    "https://raw.githubusercontent.com/matthewreagan/WebstersEnglishDictionary/master/dictionary.json"
)
DEFAULT_PERSONAL_DICT = Path(
    os.environ.get("NOVA_PERSONAL_DICT", str(Path.home() / ".nova" / "personal_dictionary.txt"))
)
SYSTEM_WORDS_PATH = Path("/usr/share/dict/words")

_DEFAULT_PREDICTOR: Optional["SpellingPredictor"] = None
_DEFAULT_LOOKUP: Optional["ReferenceLookup"] = None


def get_default_predictor() -> "SpellingPredictor":
    global _DEFAULT_PREDICTOR
    if _DEFAULT_PREDICTOR is None:
        _DEFAULT_PREDICTOR = SpellingPredictor()
    return _DEFAULT_PREDICTOR


def get_default_lookup() -> "ReferenceLookup":
    global _DEFAULT_LOOKUP
    if _DEFAULT_LOOKUP is None:
        _DEFAULT_LOOKUP = ReferenceLookup(predictor=get_default_predictor())
    return _DEFAULT_LOOKUP


def install_webster_1913(dest: Path = DEFAULT_WEBSTER_PATH, timeout: float = 45.0) -> Tuple[int, Path]:
    """Download public-domain Webster's 1913 Unabridged Dictionary JSON for 100% offline /webster."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        WEBSTER_1913_URL,
        headers={"User-Agent": "EVRverse-ReferenceLookup/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
    parsed = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict) or len(parsed) < 1000:
        raise ValueError("downloaded Webster's 1913 payload did not validate as a dictionary object")
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_bytes(raw_bytes)
    tmp.replace(dest)
    global _DEFAULT_LOOKUP
    if _DEFAULT_LOOKUP is not None:
        _DEFAULT_LOOKUP._webster_data = None
    return len(parsed), dest


class _CFRange(Structure):
    _fields_ = [("location", c_long), ("length", c_long)]


def _strip_html(raw: str) -> str:
    text = re.sub(r"<style[^>]*>.*?</style>", " ", raw, flags=re.S | re.I)
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.S | re.I)
    # Preserve real dictionary POS headers (se1) vs numbered senses (msDict/se2/subEntryBlock).
    text = re.sub(r"<span[^>]+class=\"[^\"]*\bse1\b[^\"]*\"[^>]*>", "\n§POS§ ", text, flags=re.I)
    text = re.sub(r"<span[^>]+class=\"[^\"]*(?:se2|msDict|subEntryBlock)[^\"]*\"[^>]*>", "\n§SENSE§ ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return text.strip()


def format_numbered_definitions(raw_text: str) -> str:
    """Split a macOS DictionaryServices definition blob into clean POS headers + numbered definitions (1. 2. 3. ...)."""
    raw = (raw_text or "").strip()
    if not raw:
        return ""

    if "§SENSE§" in raw or "§POS§" in raw:
        tokens = re.split(r"(§POS§|§SENSE§)", raw)
        lines: List[str] = []
        sense_num = 1
        mode = "HEAD"
        for tok in tokens:
            if tok == "§POS§":
                mode = "POS"
                continue
            if tok == "§SENSE§":
                mode = "SENSE"
                continue
            c = re.sub(r"\s+", " ", tok).strip()
            if not c or re.fullmatch(r"[\d•]+", c):
                continue
            if mode == "HEAD":
                lines.append(c)
            elif mode == "POS":
                c = re.sub(r"^(?:•|\d+)\s+", "", c).strip()
                if c:
                    lines.append(f"— {c} —")
            else:
                c = re.sub(r"^(?:•|\d+)\s+", "", c).strip()
                if c:
                    lines.append(f"{sense_num}. {c}")
                    sense_num += 1
        return "\n".join(lines) if lines else raw

    text = re.sub(r"\s+", " ", raw).strip()
    parts = [p.strip() for p in re.split(r"\s+•\s+", text) if p.strip()]
    if len(parts) <= 1:
        return f"1. {text}"
    return "\n".join(f"{i}. {p}" for i, p in enumerate(parts, start=1))


def _damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    """Bounded Damerau-Levenshtein distance (catches transpositions like recieve -> receive)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    prev2 = None
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = a[i - 1]
        row_min = i
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1] and prev2 is not None:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev1
        prev1 = curr
    return prev1[lb]


class SpellingPredictor:
    """Fast offline prefix + fuzzy spelling predictor backed by /usr/share/dict/words."""

    def __init__(
        self,
        words_path: Path = SYSTEM_WORDS_PATH,
        personal_path: Path = DEFAULT_PERSONAL_DICT,
        extra_words: Optional[List[str]] = None,
    ) -> None:
        self._words_sorted: List[str] = []
        self._words_set: set[str] = set()
        self._by_first_and_len: Dict[Tuple[str, int], List[str]] = {}
        self._load(words_path, personal_path, extra_words or [])

    def _load(self, words_path: Path, personal_path: Path, extra_words: List[str]) -> None:
        raw_words: set[str] = set()
        for path in (words_path, personal_path):
            try:
                if path.is_file():
                    with path.open("r", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            w = line.strip()
                            if w and w.isalpha() and len(w) >= 2:
                                raw_words.add(w.lower())
            except OSError:
                continue
        for w in extra_words:
            clean = (w or "").strip().lower()
            if clean:
                raw_words.add(clean)
        self._words_sorted = sorted(raw_words)
        self._words_set = raw_words
        buckets: Dict[Tuple[str, int], List[str]] = {}
        for w in self._words_sorted:
            key = (w[0], len(w))
            buckets.setdefault(key, []).append(w)
        self._by_first_and_len = buckets

    def suggest(self, query: str, limit: int = 7) -> List[str]:
        """Return prefix completions first, then fuzzy spelling corrections (handles misspellings)."""
        q = (query or "").strip().lower()
        if not q or not self._words_sorted:
            return []

        results: List[str] = []
        seen: set[str] = set()

        # 1. Exact match first if valid word
        if q in self._words_set:
            results.append(q)
            seen.add(q)

        # 2. Fast binary-search prefix completions (prefer shorter, more common words)
        idx = bisect_left(self._words_sorted, q)
        prefixes: List[str] = []
        while idx < len(self._words_sorted) and len(prefixes) < 60:
            w = self._words_sorted[idx]
            if not w.startswith(q):
                break
            if w not in seen:
                prefixes.append(w)
            idx += 1
        prefixes.sort(key=lambda w: (len(w), w))
        for w in prefixes[:limit]:
            if len(results) >= limit:
                break
            results.append(w)
            seen.add(w)

        if len(results) >= limit:
            return results[:limit]

        # 3. Fuzzy edit-distance / transposition spelling corrections (for "how do I spell this?")
        qlen = len(q)
        max_dist = 1 if qlen <= 4 else 2
        candidates: List[Tuple[int, int, str]] = []
        first_chars = {q[0]}
        # Common phonetic/initial-letter confusions (f/p for pharaoh, c/k/s, g/j, w/r)
        phonetic_pairs = {"f": "p", "p": "f", "k": "c", "c": "ks", "s": "c", "j": "g", "g": "j", "n": "k", "r": "w"}
        for alt in phonetic_pairs.get(q[0], ""):
            first_chars.add(alt)

        for fc in first_chars:
            for length in range(max(2, qlen - max_dist), qlen + max_dist + 2):
                for w in self._by_first_and_len.get((fc, length), ()):
                    if w in seen:
                        continue
                    d = _damerau_levenshtein(q, w, max_dist=max_dist)
                    if d <= max_dist:
                        candidates.append((d, abs(len(w) - qlen), w))

        candidates.sort(key=lambda t: (t[0], t[1], t[2]))
        for _, _, w in candidates:
            if len(results) >= limit:
                break
            if w not in seen:
                results.append(w)
                seen.add(w)

        # 4. Phonetic normalization + difflib fallback for longer phonetic misses (e.g., "faroah" -> "pharaoh")
        if len(results) < limit and qlen >= 4:
            def _phonetic(s: str) -> str:
                return s.replace("ph", "f").replace("ck", "k").replace("qu", "kw")

            q_ph = _phonetic(q)
            pool: List[str] = []
            for fc in first_chars:
                for length in range(max(3, qlen - 2), qlen + 3):
                    pool.extend(self._by_first_and_len.get((fc, length), ()))
            # Check phonetic edit distance first
            ph_hits: List[Tuple[int, str]] = []
            for w in pool:
                if w in seen:
                    continue
                d = _damerau_levenshtein(q_ph, _phonetic(w), max_dist=2)
                if d <= 2:
                    ph_hits.append((d, w))
            ph_hits.sort()
            for _, w in ph_hits:
                if len(results) >= limit:
                    break
                results.append(w)
                seen.add(w)
            for w in difflib.get_close_matches(q, pool, n=limit, cutoff=0.68):
                if len(results) >= limit:
                    break
                if w not in seen:
                    results.append(w)
                    seen.add(w)

        return results[:limit]


class ReferenceLookup:
    """Unified macOS DictionaryServices + Webster's 1913 + Wikipedia + Spelling Predictor."""

    def __init__(
        self,
        *,
        webster_path: Path = DEFAULT_WEBSTER_PATH,
        predictor: Optional[SpellingPredictor] = None,
        wiki_timeout: float = 3.5,
    ) -> None:
        self.webster_path = webster_path
        self._predictor = predictor
        self.wiki_timeout = wiki_timeout
        self._webster_data: Optional[Dict[str, str]] = None
        self._cf = None
        self._cs = None
        self._ready = False
        self._init_macos_frameworks()

    @property
    def predictor(self) -> SpellingPredictor:
        if self._predictor is None:
            self._predictor = SpellingPredictor()
        return self._predictor

    def _init_macos_frameworks(self) -> None:
        if sys.platform != "darwin":
            return
        try:
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cs = ctypes.CDLL("/System/Library/Frameworks/CoreServices.framework/CoreServices")

            cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_int]
            cf.CFStringCreateWithCString.restype = c_void_p
            cf.CFStringGetLength.argtypes = [c_void_p]
            cf.CFStringGetLength.restype = c_long
            cf.CFStringGetMaximumSizeForEncoding.argtypes = [c_long, c_int]
            cf.CFStringGetMaximumSizeForEncoding.restype = c_long
            cf.CFStringGetCString.argtypes = [c_void_p, c_char_p, c_long, c_int]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFSetGetCount.argtypes = [c_void_p]
            cf.CFSetGetCount.restype = c_long
            cf.CFSetGetValues.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
            cf.CFArrayGetCount.argtypes = [c_void_p]
            cf.CFArrayGetCount.restype = c_long
            cf.CFArrayGetValueAtIndex.argtypes = [c_void_p, c_long]
            cf.CFArrayGetValueAtIndex.restype = c_void_p
            cf.CFRelease.argtypes = [c_void_p]

            cs.DCSCopyTextDefinition.argtypes = [c_void_p, c_void_p, _CFRange]
            cs.DCSCopyTextDefinition.restype = c_void_p
            cs.DCSGetActiveDictionaries.restype = c_void_p
            cs.DCSDictionaryGetName.argtypes = [c_void_p]
            cs.DCSDictionaryGetName.restype = c_void_p
            cs.DCSCopyRecordsForSearchString.argtypes = [c_void_p, c_void_p, c_long, c_long]
            cs.DCSCopyRecordsForSearchString.restype = c_void_p
            cs.DCSRecordCopyData.argtypes = [c_void_p]
            cs.DCSRecordCopyData.restype = c_void_p

            self._cf = cf
            self._cs = cs
            self._ready = True
        except Exception:
            self._ready = False

    def _cf_to_str(self, ref: Any) -> str:
        if not ref or not self._cf:
            return ""
        length = self._cf.CFStringGetLength(ref)
        if length <= 0:
            return ""
        max_sz = self._cf.CFStringGetMaximumSizeForEncoding(length, _K_CF_STRING_ENCODING_UTF8) + 1
        buf = ctypes.create_string_buffer(max_sz)
        ok = self._cf.CFStringGetCString(ref, buf, max_sz, _K_CF_STRING_ENCODING_UTF8)
        return buf.value.decode("utf-8", errors="replace") if ok else ""

    def list_dictionaries(self) -> List[str]:
        """List all active macOS Dictionary.app dictionaries plus Webster's 1913 status."""
        names: List[str] = []
        if self._ready and self._cf and self._cs:
            # CoreFoundation Get-rule: DCSGetActiveDictionaries returns an unowned CFSet (do NOT CFRelease).
            dset = self._cs.DCSGetActiveDictionaries()
            if dset:
                count = self._cf.CFSetGetCount(dset)
                arr = (c_void_p * count)()
                self._cf.CFSetGetValues(dset, arr)
                for i in range(count):
                    name_ref = self._cs.DCSDictionaryGetName(arr[i])
                    name = self._cf_to_str(name_ref)
                    if name:
                        names.append(name)
        if self.webster_path.is_file():
            names.append("Webster's 1913 Unabridged (Offline)")
        return names

    def _query_specific_dict(self, term: str, name_substr: str, max_chars: int = 8000) -> Optional[Tuple[str, str]]:
        """Query a specific macOS dictionary whose name contains `name_substr`, collecting ALL matching records."""
        if not self._ready or not self._cf or not self._cs:
            return None
        # CoreFoundation Get-rule: dset is unowned (do NOT CFRelease).
        dset = self._cs.DCSGetActiveDictionaries()
        if not dset:
            return None
        cf_term = self._cf.CFStringCreateWithCString(None, term.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8)
        if not cf_term:
            return None
        needle = name_substr.lower()
        try:
            count = self._cf.CFSetGetCount(dset)
            arr = (c_void_p * count)()
            self._cf.CFSetGetValues(dset, arr)
            for i in range(count):
                d_ref = arr[i]
                d_name = self._cf_to_str(self._cs.DCSDictionaryGetName(d_ref))
                if needle not in d_name.lower():
                    continue
                recs = self._cs.DCSCopyRecordsForSearchString(d_ref, cf_term, 0, 0)
                if not recs:
                    continue
                try:
                    rcount = self._cf.CFArrayGetCount(recs)
                    if rcount <= 0:
                        continue
                    collected: List[str] = []
                    for r_idx in range(min(rcount, 12)):
                        rec = self._cf.CFArrayGetValueAtIndex(recs, r_idx)
                        data_ref = self._cs.DCSRecordCopyData(rec)
                        if not data_ref:
                            continue
                        try:
                            text = _strip_html(self._cf_to_str(data_ref))
                            if text and text not in collected:
                                collected.append(text)
                        finally:
                            self._cf.CFRelease(data_ref)
                    if collected:
                        combined = "\n".join(collected)
                        return d_name, format_numbered_definitions(combined)[:max_chars]
                finally:
                    self._cf.CFRelease(recs)
        finally:
            self._cf.CFRelease(cf_term)
        return None

    def define(self, term: str, *, dict_name: Optional[str] = None, max_chars: int = 8000) -> Dict[str, Any]:
        clean = (term or "").strip()
        if not clean:
            return {"found": False, "term": "", "source": None, "text": None, "suggestions": []}

        if dict_name:
            if "webster" in dict_name.lower():
                return self.webster(clean, max_chars=max_chars)
            hit = self._query_specific_dict(clean, dict_name, max_chars=max_chars)
            if hit:
                return {"found": True, "term": clean, "source": hit[0], "text": hit[1], "suggestions": []}
            return {
                "found": False,
                "term": clean,
                "source": dict_name,
                "text": None,
                "suggestions": self.predictor.suggest(clean, limit=6),
            }

        # Prefer querying all records from the primary English dictionary so every sense is returned numbered.
        for preferred in ("new oxford american", "oxford dictionary of english", "apple dictionary"):
            hit = self._query_specific_dict(clean, preferred, max_chars=max_chars)
            if hit:
                return {"found": True, "term": clean, "source": hit[0], "text": hit[1], "suggestions": []}

        if self._ready and self._cf and self._cs:
            cf_w = self._cf.CFStringCreateWithCString(None, clean.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8)
            if cf_w:
                try:
                    length = self._cf.CFStringGetLength(cf_w)
                    res = self._cs.DCSCopyTextDefinition(None, cf_w, _CFRange(0, length))
                    if res:
                        try:
                            text = self._cf_to_str(res).strip()
                            if text:
                                return {
                                    "found": True,
                                    "term": clean,
                                    "source": "macOS Dictionary.app",
                                    "text": format_numbered_definitions(text)[:max_chars],
                                    "suggestions": [],
                                }
                        finally:
                            self._cf.CFRelease(res)
                finally:
                    self._cf.CFRelease(cf_w)

        return {
            "found": False,
            "term": clean,
            "source": "macOS Dictionary.app",
            "text": None,
            "suggestions": self.predictor.suggest(clean, limit=6),
        }

    def thesaurus(self, term: str, *, max_chars: int = 900) -> Dict[str, Any]:
        clean = (term or "").strip()
        if not clean:
            return {"found": False, "term": "", "source": "Thesaurus", "text": None, "suggestions": []}
        hit = self._query_specific_dict(clean, "thesaurus", max_chars=max_chars)
        if hit:
            return {"found": True, "term": clean, "source": hit[0], "text": hit[1], "suggestions": []}
        return {
            "found": False,
            "term": clean,
            "source": "macOS Thesaurus",
            "text": None,
            "suggestions": self.predictor.suggest(clean, limit=6),
        }

    def _load_webster(self) -> Dict[str, str]:
        if self._webster_data is not None:
            return self._webster_data
        if self.webster_path.is_file():
            try:
                raw = json.loads(self.webster_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._webster_data = {str(k).lower(): str(v) for k, v in raw.items()}
                    return self._webster_data
            except Exception:
                pass
        self._webster_data = {}
        return self._webster_data

    def webster(self, term: str, *, max_chars: int = 900) -> Dict[str, Any]:
        clean = (term or "").strip()
        if not clean:
            return {"found": False, "term": "", "source": "Webster's 1913", "text": None, "suggestions": []}
        data = self._load_webster()
        if data:
            entry = data.get(clean.lower())
            if entry:
                return {
                    "found": True,
                    "term": clean,
                    "source": "Webster's 1913 Unabridged (Offline)",
                    "text": entry[:max_chars],
                    "suggestions": [],
                }
        # Fallback to macOS Dictionary.app if Webster's 1913 JSON isn't installed or misses a modern word
        fallback = self.define(clean, max_chars=max_chars)
        if fallback["found"]:
            note = (
                "macOS Dictionary.app (Webster's 1913 offline DB not installed at "
                f"{self.webster_path})"
                if not data
                else "macOS Dictionary.app (not in Webster's 1913)"
            )
            fallback["source"] = note
            return fallback
        return {
            "found": False,
            "term": clean,
            "source": "Webster's 1913",
            "text": None,
            "suggestions": self.predictor.suggest(clean, limit=6),
        }

    def wiki(self, term: str, *, max_chars: int = 900) -> Dict[str, Any]:
        clean = (term or "").strip()
        if not clean:
            return {"found": False, "term": "", "source": "Wikipedia", "text": None, "suggestions": []}
        slug = urllib.parse.quote(clean.replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        req = urllib.request.Request(url, headers={"User-Agent": "EVRverse-ReferenceLookup/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=self.wiki_timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            extract = str(data.get("extract") or "").strip()
            title = str(data.get("title") or clean)
            page_url = str(((data.get("content_urls") or {}).get("desktop") or {}).get("page") or "")
            if extract:
                body = f"{title}: {extract[:max_chars]}"
                if page_url:
                    body += f"\n({page_url})"
                return {"found": True, "term": clean, "source": "Wikipedia", "text": body, "suggestions": []}
        except Exception:
            pass
        return {
            "found": False,
            "term": clean,
            "source": "Wikipedia",
            "text": None,
            "suggestions": self.predictor.suggest(clean, limit=6),
        }


def format_result(res: Dict[str, Any]) -> str:
    if res.get("found"):
        return f"[{res.get('source') or 'Reference'}]\n{res.get('text') or ''}"
    sug = res.get("suggestions") or []
    base = f"No entry found for '{res.get('term', '')}' in {res.get('source') or 'Reference'}."
    if sug:
        base += f"\nDid you mean: {', '.join(sug)}?"
    return base


def main() -> int:
    parser = argparse.ArgumentParser(description="EVR unified Dictionary, Thesaurus, Webster's 1913, Wikipedia & Fuzzy Spelling CLI.")
    parser.add_argument("cmd", choices=("define", "thesaurus", "webster", "wiki", "suggest", "dicts", "install-webster"))
    parser.add_argument("query", nargs="*", help="Word, term, or phrase")
    parser.add_argument("--dict", dest="dict_name", default=None, help="Filter to a specific macOS dictionary name")
    parser.add_argument("--limit", type=int, default=7)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args, extra = parser.parse_known_args()
    # Queries that start with "-" (e.g. "-foo") are treated as part of the query, not CLI flags.
    args.query = list(args.query) + [t for t in extra if t != "--"]

    if args.cmd == "install-webster":
        count, dest = install_webster_1913()
        if args.as_json:
            print(json.dumps({"installed": True, "entries": count, "path": str(dest)}))
        else:
            print(f"Installed Webster's 1913 Unabridged ({count:,} entries) -> {dest}")
        return 0

    ref = get_default_lookup()
    q = " ".join(args.query).strip()

    if args.cmd == "dicts":
        dicts = ref.list_dictionaries()
        if args.as_json:
            print(json.dumps({"dictionaries": dicts}, indent=2))
        else:
            print("\n".join(f"- {d}" for d in dicts) if dicts else "(no active dictionaries)")
        return 0

    if args.cmd == "suggest":
        sugs = ref.predictor.suggest(q, limit=args.limit)
        if args.as_json:
            print(json.dumps({"query": q, "suggestions": sugs}))
        else:
            print("\n".join(sugs))
        return 0

    if args.cmd == "define":
        res = ref.define(q, dict_name=args.dict_name)
    elif args.cmd == "thesaurus":
        res = ref.thesaurus(q)
    elif args.cmd == "webster":
        res = ref.webster(q)
    else:
        res = ref.wiki(q)

    if args.as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(format_result(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
