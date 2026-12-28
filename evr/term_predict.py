"""Zero-dependency live ANSI spelling-prediction hover box for Terminal REPLs.

When typing `/define <word>`, `/thesaurus <word>`, `/webster <word>`, or `/wiki <word>`
(including `/define --dict "Oxford" <word>`), renders a rounded hover selection box
directly below the input line with live prefix + fuzzy spelling predictions
(↑/↓ select, Tab complete, Enter submit, Esc dismiss).
"""
from __future__ import annotations

import os
import re
import select
import sys
from typing import Callable, List, Optional, Tuple

from evr.reference_lookup import SpellingPredictor, get_default_predictor

LOOKUP_COMMANDS = ("/define ", "/thesaurus ", "/webster ", "/wiki ")
_DICT_FLAG_RE = re.compile(r'^(-\-dict\s+(?:"[^"]*"|\'[^\']*\'|\S+)\s+)(.*)$', re.IGNORECASE)


def extract_lookup_prefix(buf: str) -> Optional[Tuple[str, str]]:
    """If `buf` is a lookup command with a partial word, return (cmd_prefix, query)."""
    stripped_left = buf.lstrip()
    low = stripped_left.lower()
    lead = len(buf) - len(stripped_left)
    for cmd in LOOKUP_COMMANDS:
        if low.startswith(cmd):
            prefix_end = lead + len(cmd)
            rest = buf[prefix_end:]
            if cmd == "/define " and rest.lstrip().lower().startswith("--dict "):
                ws = len(rest) - len(rest.lstrip())
                m = _DICT_FLAG_RE.match(rest[ws:])
                if not m:
                    return None
                flag_part, tail = m.group(1), m.group(2)
                prefix_end += ws + len(flag_part)
                rest = tail
            q = rest.strip()
            if len(q) >= 2 and " " not in q:
                trail_ws = len(rest) - len(rest.lstrip())
                return buf[: prefix_end + trail_ws], q
    return None


def parse_dict_flag_and_query(raw_query: str) -> Tuple[Optional[str], str]:
    """Parse optional `--dict "New Oxford" <term>` or `--dict Oxford <term>`."""
    s = (raw_query or "").strip()
    m = _DICT_FLAG_RE.match(s)
    if not m:
        return None, s
    flag_chunk = m.group(1).strip()
    val = flag_chunk[len("--dict") :].strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        val = val[1:-1]
    return (val or None), m.group(2).strip()


def render_hover_box(suggestions: List[str], selected: int, width: int = 44) -> List[str]:
    """Build ANSI lines for a compact rounded prediction box."""
    if not suggestions:
        return []
    inner_w = max(width, max(len(s) for s in suggestions) + 6, 36)
    top = f"\033[38;5;141m╭─ \033[1;38;5;87mSpelling Predictions\033[0;38;5;141m {'─' * max(1, inner_w - 22)}╮\033[0m"
    rows = [top]
    for idx, word in enumerate(suggestions):
        pad = " " * max(1, inner_w - len(word) - 3)
        if idx == selected:
            rows.append(
                f"\033[38;5;141m│\033[0m \033[1;38;5;232;48;5;87m ▸ {word}{pad}\033[0m\033[38;5;141m│\033[0m"
            )
        else:
            rows.append(
                f"\033[38;5;141m│\033[0m   \033[38;5;252m{word}{pad}\033[38;5;141m│\033[0m"
            )
    hint = "↑/↓ move · Tab fill · Enter go"
    hint_pad = " " * max(1, inner_w - len(hint) - 1)
    rows.append(f"\033[38;5;141m╰─ \033[38;5;244m{hint}{hint_pad}\033[38;5;141m╯\033[0m")
    return rows


def _read_utf8_char(fd: int) -> str:
    """Read one full UTF-8 character from `fd` without dropping multi-byte codepoints."""
    b0 = os.read(fd, 1)
    if not b0:
        return ""
    first = b0[0]
    extra = 0
    if (first & 0xE0) == 0xC0:
        extra = 1
    elif (first & 0xF0) == 0xE0:
        extra = 2
    elif (first & 0xF8) == 0xF0:
        extra = 3
    data = bytearray(b0)
    while extra > 0:
        chunk = os.read(fd, extra)
        if not chunk:
            break
        data.extend(chunk)
        extra -= len(chunk)
    return bytes(data).decode("utf-8", errors="replace")


def _read_escape_sequence(fd: int) -> str:
    """Read a full ANSI CSI/SS3 escape sequence so trailing `~` bytes never leak into input."""
    if not select.select([fd], [], [], 0.025)[0]:
        return ""
    c1 = os.read(fd, 1).decode("latin1", errors="ignore")
    if c1 not in ("[", "O"):
        return c1
    seq = c1
    for _ in range(8):
        if not select.select([fd], [], [], 0.015)[0]:
            break
        ch = os.read(fd, 1).decode("latin1", errors="ignore")
        if not ch:
            break
        seq += ch
        if 0x40 <= ord(ch) <= 0x7E:
            break
    return seq


def read_prompt_with_predictions(
    prompt_str: str = "\n\033[1;36m✦ claw>\033[0m ",
    predictor: Optional[SpellingPredictor] = None,
    suggest_fn: Optional[Callable[[str, int], List[str]]] = None,
) -> str:
    """Read a line from TTY with a live spelling-prediction hover dropdown for lookup commands."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return input(prompt_str)
    try:
        import termios
        import tty
    except ImportError:
        return input(prompt_str)

    if suggest_fn is None:
        pred = predictor or get_default_predictor()
        suggest_fn = pred.suggest

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    buf = ""
    suggestions: List[str] = []
    selected = 0
    dismissed = False
    drawn_rows = 0

    def _clear_box() -> None:
        nonlocal drawn_rows
        if drawn_rows > 0:
            sys.stdout.write("\033[s")
            for _ in range(drawn_rows):
                sys.stdout.write("\r\n\033[2K")
            sys.stdout.write("\033[u")
            drawn_rows = 0

    def _redraw() -> None:
        nonlocal drawn_rows
        _clear_box()
        clean_prompt = prompt_str.lstrip("\n")
        sys.stdout.write(f"\r\033[2K{clean_prompt}{buf}")
        if suggestions and not dismissed:
            box_lines = render_hover_box(suggestions, selected)
            sys.stdout.write("\033[s")
            for ln in box_lines:
                sys.stdout.write(f"\r\n\033[2K  {ln}")
            sys.stdout.write("\033[u")
            drawn_rows = len(box_lines)
        sys.stdout.flush()

    def _refresh_suggestions() -> None:
        nonlocal suggestions, selected, dismissed
        match = extract_lookup_prefix(buf)
        if match is None:
            suggestions = []
            selected = 0
            dismissed = False
            return
        _, q = match
        suggestions = suggest_fn(q, 6)
        if selected >= len(suggestions):
            selected = 0

    if prompt_str.startswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.write(prompt_str.lstrip("\n"))
    sys.stdout.flush()

    try:
        tty.setcbreak(fd)
        while True:
            ch = _read_utf8_char(fd)
            if not ch:
                raise EOFError
            if ch in ("\r", "\n"):
                if suggestions and not dismissed and 0 <= selected < len(suggestions):
                    match = extract_lookup_prefix(buf)
                    if match is not None and match[1].lower() != suggestions[selected].lower():
                        buf = match[0] + suggestions[selected]
                _clear_box()
                clean_prompt = prompt_str.lstrip("\n")
                sys.stdout.write(f"\r\033[2K{clean_prompt}{buf}\r\n")
                sys.stdout.flush()
                return buf
            if ch == "\x03":  # Ctrl+C
                _clear_box()
                sys.stdout.write("^C\r\n")
                sys.stdout.flush()
                raise KeyboardInterrupt
            if ch == "\x04":  # Ctrl+D
                if not buf:
                    _clear_box()
                    raise EOFError
                continue
            if ch == "\t":  # Tab fills selected prediction
                if suggestions and not dismissed and 0 <= selected < len(suggestions):
                    match = extract_lookup_prefix(buf)
                    if match is not None:
                        buf = match[0] + suggestions[selected]
                        suggestions = []
                        selected = 0
                        _redraw()
                continue
            if ch in ("\x7f", "\b"):  # Backspace
                if buf:
                    buf = buf[:-1]
                    dismissed = False
                    _refresh_suggestions()
                    _redraw()
                continue
            if ch == "\x1b":  # Escape or CSI/SS3 key sequence
                seq = _read_escape_sequence(fd)
                if seq == "[A":  # Up arrow
                    if suggestions and not dismissed:
                        selected = (selected - 1) % len(suggestions)
                        _redraw()
                elif seq == "[B":  # Down arrow
                    if suggestions and not dismissed:
                        selected = (selected + 1) % len(suggestions)
                        _redraw()
                elif seq == "":  # Bare Esc dismisses hover box
                    dismissed = True
                    _redraw()
                continue
            if ch >= " ":
                buf += ch
                dismissed = False
                _refresh_suggestions()
                _redraw()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
