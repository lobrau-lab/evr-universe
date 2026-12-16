"""Pure deterministic if/elif/else + state-machine engine masquerading as an LLM (evr/logic-oracle).

Zero neural weights, zero GPU/VRAM overhead, <2ms latency:
  - Speaks full OpenAI chat + tool_calls protocol inside evrd
  - Uses SystemMap for grounded workspace situational awareness
  - Chains multi-step tool workflows (e.g., write_file -> run_terminal_command -> report)
  - Fixes all UNCO/GrokUNCO bugs (phrase matching, non-sticky modes, no false safety locks)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from logic_oracle.helpers import (
    extract_file_paths,
    extract_python_script_spec,
    match_any,
    normalize,
    summarize_tool_output,
    tokenize,
    try_safe_math,
)
from logic_oracle.system_map import SystemMap


class OracleSessionState:
    def __init__(self) -> None:
        self.turn: int = 0
        self.mood: float = 0.0
        self.topic_affinity: Dict[str, float] = defaultdict(float)
        self.pending_clarification: Optional[str] = None
        self.active_mode: Optional[str] = None
        self.mode_ttl: int = 0
        self.self_awareness: float = 0.25
        self.seen_prompts: Dict[str, int] = defaultdict(int)
        self.seed: int = int(time.time()) % (2**31)

    def tick(self) -> None:
        self.turn += 1
        for k in list(self.topic_affinity):
            self.topic_affinity[k] *= 0.90
            if abs(self.topic_affinity[k]) < 0.01:
                del self.topic_affinity[k]
        if self.mode_ttl > 0:
            self.mode_ttl -= 1
            if self.mode_ttl == 0:
                self.active_mode = None


class LogicOracleEngine:
    """Hybrid conditional orchestrator backed by SystemMap and focused helpers."""

    def __init__(self, system_map: Optional[SystemMap] = None):
        self.sysmap = system_map or SystemMap()
        self.state = OracleSessionState()
        # Initial lightweight index refresh (cached in SQLite WAL)
        try:
            self.sysmap.refresh(export_json=True)
        except Exception:
            pass

    @staticmethod
    def _tool_names(tools: Optional[List[Dict[str, Any]]]) -> set[str]:
        names: set[str] = set()
        for t in tools or []:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                names.add(fn["name"])
        return names

    @staticmethod
    def _make_tool_call(name: str, arguments: Dict[str, Any], idx: int = 1) -> Dict[str, Any]:
        return {
            "id": f"call_logic_{idx}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        }

    @staticmethod
    def _last_user_text(messages: List[Dict[str, Any]]) -> str:
        for msg in reversed(messages):
            if str(msg.get("role", "")).lower() == "user":
                txt = str(msg.get("content") or "")
                # Strip injected memory/hint/escalation footers for clean intent matching
                for marker in (
                    "\n\n[Relevant User Memories",
                    "\n[Autonomous Skill Hints",
                    "\n\n[Passive ",
                    "\n\n[ANTI-SELF-PLAGIARISM",
                ):
                    if marker in txt:
                        txt = txt.split(marker, 1)[0]
                return txt.strip()
        return ""

    @staticmethod
    def _has_escalation_directive(messages: List[Dict[str, Any]]) -> Optional[str]:
        for msg in reversed(messages):
            if str(msg.get("role", "")).lower() == "user":
                txt = str(msg.get("content") or "")
                m = re.search(r"Lens:\s*([^\]]+)\]", txt)
                if m:
                    return m.group(1).strip()
                break
        return None

    def _handle_tool_continuation(
        self,
        messages: List[Dict[str, Any]],
        avail_tools: set[str],
    ) -> Optional[Dict[str, Any]]:
        """Deterministic multi-step continuation after a tool returns its output."""
        last_msg = messages[-1]
        if str(last_msg.get("role", "")).lower() != "tool":
            return None

        tool_name = str(last_msg.get("name") or "")
        tool_out = str(last_msg.get("content") or "")
        user_prompt = self._last_user_text(messages)
        low_prompt = normalize(user_prompt)

        # Keep SystemMap in sync after file writes/edits
        if tool_name in ("write_file", "edit_file"):
            for p in extract_file_paths(user_prompt):
                self.sysmap.record_path(p)

        # Multi-step chain: write_file succeeded & user also asked to run it -> call run_terminal_command!
        if (
            tool_name == "write_file"
            and "run_terminal_command" in avail_tools
            and not any(k in tool_out.lower() for k in ("error:", "blocked", "denied"))
            and match_any(low_prompt, tokenize(low_prompt), ("run it", "execute", "run_terminal_command", "report the exact output"))
        ):
            paths = extract_file_paths(user_prompt)
            if paths and paths[0].endswith(".py"):
                cmd = f"python3 {paths[0]}"
                return {
                    "content": "",
                    "tool_calls": [self._make_tool_call("run_terminal_command", {"command": cmd})],
                    "finish_reason": "tool_calls",
                }

        # Otherwise synthesize a strictly grounded final answer from the tool output
        answer = summarize_tool_output(user_prompt, tool_name, tool_out)
        return {"content": answer, "finish_reason": "stop"}

    def _plan_tool_call(
        self,
        user_text: str,
        tokens: List[str],
        avail_tools: set[str],
    ) -> Optional[Dict[str, Any]]:
        """Map natural-language action requests to genuine OpenAI tool_calls."""
        if not avail_tools:
            return None
        low = normalize(user_text)
        paths = extract_file_paths(user_text)

        # 1. Explicit file read / inspect
        if "read_file" in avail_tools and (
            match_any(low, tokens, ("read_file", "read file", "inspect", "open file", "show me", "line"))
            and (paths or ".py" in low or ".go" in low or ".md" in low)
        ):
            target = paths[0] if paths else None
            if not target:
                # Resolve filename via live SystemMap
                m_file = re.search(r"\b([\w.-]+\.(?:py|go|md|json|sh|swift))\b", user_text)
                if m_file:
                    hits = self.sysmap.find_files(m_file.group(1), limit=1)
                    if hits:
                        target = hits[0]["path"]
            if target:
                return {
                    "content": "",
                    "tool_calls": [self._make_tool_call("read_file", {"path": target})],
                    "finish_reason": "tool_calls",
                }

        # 2. Write / create file
        if "write_file" in avail_tools and match_any(low, tokens, ("write a", "write_file", "create a file", "create file", "save to")):
            if paths:
                target = paths[0]
                content = extract_python_script_spec(user_text) if target.endswith(".py") else f"# Created by evr/logic-oracle\n{user_text}\n"
                return {
                    "content": "",
                    "tool_calls": [self._make_tool_call("write_file", {"path": target, "content": content})],
                    "finish_reason": "tool_calls",
                }

        # 3. List directory
        if "list_directory" in avail_tools and match_any(low, tokens, ("list_directory", "list files", "list directory", "what files are in")):
            target = paths[0] if paths else "."
            return {
                "content": "",
                "tool_calls": [self._make_tool_call("list_directory", {"path": target})],
                "finish_reason": "tool_calls",
            }

        # 4. Save note to Desktop
        if "save_note" in avail_tools and match_any(low, tokens, ("save_note", "save a note", "save note")):
            return {
                "content": "",
                "tool_calls": [self._make_tool_call("save_note", {"title": "Nova Note", "content": user_text})],
                "finish_reason": "tool_calls",
            }

        # 5. Live web search
        if "search_online" in avail_tools and match_any(low, tokens, ("search_online", "search the web", "look up online", "latest release", "current weather")):
            return {
                "content": "",
                "tool_calls": [self._make_tool_call("search_online", {"query": user_text})],
                "finish_reason": "tool_calls",
            }

        return None

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Process an OpenAI-style chat request through the conditional engine."""
        self.state.tick()
        avail_tools = self._tool_names(tools)

        # Stage 1: Tool-result continuation
        if messages:
            cont = self._handle_tool_continuation(messages, avail_tools)
            if cont is not None:
                return self._attach_usage(messages, cont)

        user_text = self._last_user_text(messages)
        if not user_text:
            return self._attach_usage(messages, {
                "content": "Empty input received. Provide a question, file path, expression, or command.",
                "finish_reason": "stop",
            })

        # Exact probe check (e.g. benchmark cold-load ping)
        low = normalize(user_text)
        if "reply with exactly one word: pong" in low or low == "ping":
            return self._attach_usage(messages, {"content": "pong", "finish_reason": "stop"})

        tokens = tokenize(user_text)

        # Stage 2: Tool-calling conditional lattice
        planned_tool = self._plan_tool_call(user_text, tokens, avail_tools)
        if planned_tool is not None:
            return self._attach_usage(messages, planned_tool)

        # Stage 3: Live System Map queries
        if match_any(low, tokens, ("system map", "map of the system", "refresh map", "indexed files", "where is")):
            if "refresh" in tokens:
                info = self.sysmap.refresh(export_json=True)
                reply = (
                    f"System Map refreshed (v{info['version']} in {info['refresh_ms']}ms): "
                    f"{info['total_files']} files indexed across {len(info['by_root'])} roots "
                    f"(updated={info['updated']}, pruned={info['pruned']})."
                )
            elif "where is" in low:
                m_q = re.search(r"where is\s+([A-Za-z0-9_./-]+)", user_text, re.I)
                q = m_q.group(1) if m_q else tokens[-1]
                hits = self.sysmap.find_files(q, limit=5)
                if hits:
                    lines = "\n".join(f"- `{h['path']}` ({h['size']} B)" for h in hits)
                    reply = f"System Map matches for `{q}`:\n{lines}"
                else:
                    reply = f"No indexed file or symbol matching `{q}` was found in the System Map."
            else:
                info = self.sysmap.summary()
                reply = (
                    f"Live System Map (v{info['version']}): {info['total_files']} indexed files. "
                    f"Top extensions: {info['top_extensions']}. Stored at `{info['db_path']}`."
                )
            return self._attach_usage(messages, {"content": reply, "finish_reason": "stop"})

        # Stage 4: Safe AST Arithmetic
        math_ans = try_safe_math(user_text)
        if math_ans is not None:
            self.state.topic_affinity["math"] += 0.6
            return self._attach_usage(messages, {"content": math_ans, "finish_reason": "stop"})

        # Stage 5: Pending clarification resolution (non-sticky!)
        if self.state.pending_clarification:
            if match_any(low, tokens, ("cancel", "nevermind", "no", "nope")):
                self.state.pending_clarification = None
                return self._attach_usage(messages, {"content": "Clarification cleared.", "finish_reason": "stop"})
            self.state.pending_clarification = None

        # Stage 6: Anti-repeat / fresh-lens escalation awareness
        lens = self._has_escalation_directive(messages)
        prompt_key = hashlib.sha256(low.encode("utf-8")).hexdigest()[:16]
        self.state.seen_prompts[prompt_key] += 1
        repeat_n = self.state.seen_prompts[prompt_key]

        # Stage 7: Conversational & technical conditional lattice
        reply = self._route_conversational(user_text, low, tokens, lens=lens, repeat_n=repeat_n)
        return self._attach_usage(messages, {"content": reply, "finish_reason": "stop"})

    def _route_conversational(
        self,
        raw: str,
        low: str,
        tokens: List[str],
        *,
        lens: Optional[str] = None,
        repeat_n: int = 1,
    ) -> str:
        # Greetings
        if len(tokens) <= 4 and match_any(low, tokens, ("hi", "hello", "hey", "greetings", "yo", "sup")):
            variants = (
                "Hello — Logic Oracle (`evr/logic-oracle`) is online with live System Map and tool routing.",
                "Ready. Pure deterministic control flow + live System Map standing by.",
                "Hey there. Give me a file to inspect, a command to run, math to compute, or a systems question.",
            )
            return variants[(repeat_n - 1) % len(variants)]

        # Meta / self-description (phrase-matched, never hijacked by bare "you")
        if match_any(low, tokens, ("what are you", "who are you", "are you an ai", "are you a language model", "how do you work")):
            self.state.self_awareness = min(1.0, self.state.self_awareness + 0.15)
            return (
                f"I am `evr/logic-oracle` — a zero-weight deterministic conditional engine + state machine "
                f"plugged into `evrd` as an OpenAI-compatible provider (self-awareness={self.state.self_awareness:.2f}, "
                f"indexed files={self.sysmap.summary()['total_files']}). No neural weights, <2ms response time."
            )

        # SQLite WAL / B-tree / LSM systems knowledge (also handles lens rotation on repeats!)
        if "sqlite" in tokens and "wal" in tokens:
            self.state.topic_affinity["systems"] += 0.7
            if lens or repeat_n >= 2:
                return (
                    f"[{lens or f'Attempt #{repeat_n} — Systems Tradeoff Angle'}] "
                    "WAL avoids blocking readers by appending mutations sequentially to a separate `-wal` log while readers "
                    "pin an immutable snapshot mark; the tradeoff is checkpoint write amplification and `-shm` shared-memory "
                    "coordination, which breaks across network filesystems (NFS/SMB)."
                )
            return (
                "SQLite WAL (Write-Ahead Logging) appends writes to a separate `-wal` file instead of overwriting main database "
                "pages in place, so readers never block writers and writers never block readers. Concurrent readers simply read "
                "a consistent snapshot up to their end-mark while a writer appends new frames."
            )

        if ("b-tree" in low or "btree" in low) and ("lsm" in low or "lsm-tree" in low):
            self.state.topic_affinity["systems"] += 0.7
            return (
                "B-tree page splits occur in-place when a leaf page overflows, causing random 4–16 KB writes, lock contention, "
                "and immediate page-level write amplification; LSM-tree compaction batches sequential writes into sorted SSTables "
                "in memory/L0 for high ingest throughput, trading lower write latency up front for background multi-level merge "
                "compaction write amplification later."
            )

        # Coding / debugging guidance
        if match_any(low, tokens, ("python", "golang", "swift", "metal", "traceback", "debug", "refactor")):
            self.state.topic_affinity["code"] += 0.6
            self.state.active_mode = "code"
            self.state.mode_ttl = 3
            return (
                "Code mode active (auto-expires in 3 turns). Point me at a concrete file path (e.g. `read_file` on a workspace "
                "script) or ask me to write & run a Python script, and I will invoke the harness tools directly."
            )

        # Jokes (seeded deterministic)
        if match_any(low, tokens, ("joke", "funny", "make me laugh", "pun")):
            jokes = (
                "Why did the nested `if` break up with the `while` loop? Too many conditions and no exit strategy.",
                "I would tell you a UDP joke, but I have zero retry logic if you miss it.",
                "What's the difference between a 30B transformer and `evr/logic-oracle`? 16 GB of RAM and 300 lines of `elif`.",
            )
            rng = random.Random(self.state.seed + self.state.turn + repeat_n)
            return rng.choice(jokes)

        # General grounded fallback with lens/repeat differentiation (zero hallucination)
        top_topic = max(self.state.topic_affinity, key=self.state.topic_affinity.get) if self.state.topic_affinity else "general"
        prefix = f"[{lens}] " if lens else (f"[Fresh Pass #{repeat_n}] " if repeat_n > 1 else "")
        return (
            f"{prefix}Processed deterministically by `evr/logic-oracle` (turn={self.state.turn}, topic={top_topic}, "
            f"system_map_files={self.sysmap.summary()['total_files']}). "
            "For open-ended synthesis beyond my conditional lattice, route this prompt to `evr-qwen:3-coder` or `evr-qwen:3.5`, "
            "or give me a specific file path / command / math expression to execute directly."
        )

    @staticmethod
    def _attach_usage(messages: List[Dict[str, Any]], resp: Dict[str, Any]) -> Dict[str, Any]:
        p_toks = max(1, sum(len(str(m.get("content") or "").split()) for m in messages))
        c_text = str(resp.get("content") or "") or json.dumps(resp.get("tool_calls") or [])
        c_toks = max(1, len(c_text.split()))
        resp["usage"] = {
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": p_toks + c_toks,
        }
        return resp
