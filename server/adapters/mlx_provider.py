#!/usr/bin/env python3
"""Command-provider adapter for local MLX / MLX-VLM models in evrd."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import html
import json
import os
import re
import signal
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid


def _new_tool_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:8]}"


@dataclass
class _KVSlot:
    cache: Any = None
    tokens: List[int] = field(default_factory=list)


@dataclass
class _LoadedModel:
    kind: str
    model: Any
    tok: Any
    vlm_cache_state: Any = None
    lm_slots: "OrderedDict[str, _KVSlot]" = field(default_factory=OrderedDict)
    vlm_slots: "OrderedDict[str, Any]" = field(default_factory=OrderedDict)
    active_slot_key: Optional[str] = None


@dataclass
class _GenOutput:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    truncated: bool = False


DEFAULT_RESIDENCY_BUDGET_MB = 24576
_CANCEL_REQUESTED = False


def _handle_cancel_signal(_signum: int, _frame: Any) -> None:
    global _CANCEL_REQUESTED
    _CANCEL_REQUESTED = True


def _is_cancelled() -> bool:
    return _CANCEL_REQUESTED


def _reset_cancel() -> None:
    global _CANCEL_REQUESTED
    _CANCEL_REQUESTED = False


class _GenerationCancelledError(RuntimeError):
    """Raised when an in-flight generation is cooperatively preempted via SIGUSR1."""


class _MemoryPressureError(RuntimeError):
    """Raised when active + cache UMA memory cannot be reclaimed within budget."""

    def __init__(self, message: str, telemetry: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.telemetry = telemetry or {}
        self.code = "uma_memory_pressure"
        self.http_status = 503


def _residency_budget_mb() -> int:
    raw = os.environ.get("EVR_RESIDENCY_BUDGET_MB", "").strip()
    if not raw:
        return DEFAULT_RESIDENCY_BUDGET_MB
    try:
        val = int(raw)
        return val if val > 0 else DEFAULT_RESIDENCY_BUDGET_MB
    except ValueError:
        return DEFAULT_RESIDENCY_BUDGET_MB


def _parse_wired_limit_mb(raw: Optional[str]) -> Tuple[Optional[int], bool]:
    """Parse iogpu.wired_limit_mb. Preserves None if unavailable; 0 is unreliable."""
    if raw is None:
        return None, False
    s = str(raw).strip()
    if not s:
        return None, False
    try:
        val = int(s)
    except ValueError:
        return None, False
    if val <= 0:
        return val, False
    return val, True


def _read_iogpu_wired_limit_mb(
    sysctl_fn: Optional[Callable[[], Optional[str]]] = None,
) -> Tuple[Optional[int], bool]:
    if sysctl_fn is not None:
        return _parse_wired_limit_mb(sysctl_fn())
    try:
        import subprocess

        proc = subprocess.run(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode != 0:
            return None, False
        return _parse_wired_limit_mb(proc.stdout)
    except Exception:
        return None, False


def _sample_mlx_memory_bytes(
    mx_module: Any = None,
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Sample UMA memory strictly as active + cache (never peak memory)."""
    mx = mx_module
    if mx is None:
        try:
            import mlx.core as mx  # type: ignore[no-redef]
        except Exception:
            return None, None, None
    try:
        active = int(mx.get_active_memory())
        cache = int(mx.get_cache_memory())
        return active, cache, active + cache
    except Exception:
        return None, None, None


def _clear_mlx_cache(mx_module: Any = None) -> None:
    mx = mx_module
    if mx is None:
        try:
            import mlx.core as mx  # type: ignore[no-redef]
        except Exception:
            return
    fn = getattr(mx, "clear_cache", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


def _memory_telemetry(
    active_bytes: Optional[int],
    cache_bytes: Optional[int],
    budget_mb: int,
    wired_limit_mb: Optional[int],
    wired_limit_reliable: bool,
    evicted_slots: int = 0,
) -> Dict[str, Any]:
    total_bytes = (
        active_bytes + cache_bytes
        if active_bytes is not None and cache_bytes is not None
        else None
    )
    return {
        "active_mb": round(active_bytes / (1024 * 1024), 2) if active_bytes is not None else None,
        "cache_mb": round(cache_bytes / (1024 * 1024), 2) if cache_bytes is not None else None,
        "total_mb": round(total_bytes / (1024 * 1024), 2) if total_bytes is not None else None,
        "budget_mb": budget_mb,
        "iogpu_wired_limit_mb": wired_limit_mb,
        "iogpu_wired_limit_reliable": wired_limit_reliable,
        "evicted_slots": evicted_slots,
        "accounting": "active_plus_cache",
    }


def _evict_idle_kv_slots(loaded: Optional[_LoadedModel], protected_key: Optional[str]) -> int:
    """Evict the oldest idle KV slot across lm_slots/vlm_slots, never touching protected_key."""
    if loaded is None:
        return 0
    for mapping in (loaded.lm_slots, loaded.vlm_slots):
        for key in list(mapping.keys()):
            if key == protected_key or key == loaded.active_slot_key:
                continue
            mapping.pop(key, None)
            return 1
    return 0


def _enforce_memory_budget(
    stage: str,
    loaded: Optional[_LoadedModel] = None,
    protected_key: Optional[str] = None,
    budget_mb: Optional[int] = None,
    mx_module: Any = None,
    sysctl_fn: Optional[Callable[[], Optional[str]]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Check active + cache memory against budget, evicting idle LRU slots before rejecting."""
    effective_budget_mb = _residency_budget_mb() if budget_mb is None else budget_mb
    budget_bytes = effective_budget_mb * 1024 * 1024
    wired_mb, wired_reliable = _read_iogpu_wired_limit_mb(sysctl_fn=sysctl_fn)
    evicted = 0

    active_b, cache_b, total_b = _sample_mlx_memory_bytes(mx_module=mx_module)
    if total_b is not None and total_b > budget_bytes:
        while total_b is not None and total_b > budget_bytes:
            if cancelled is not None and cancelled():
                tel = _memory_telemetry(active_b, cache_b, effective_budget_mb, wired_mb, wired_reliable, evicted)
                raise _MemoryPressureError(
                    f"UMA memory guard cancelled during {stage} at {tel['total_mb']} MB / {effective_budget_mb} MB",
                    telemetry=tel,
                )
            removed = _evict_idle_kv_slots(loaded, protected_key)
            _clear_mlx_cache(mx_module=mx_module)
            evicted += removed
            active_b, cache_b, total_b = _sample_mlx_memory_bytes(mx_module=mx_module)
            if removed == 0:
                break

    tel = _memory_telemetry(active_b, cache_b, effective_budget_mb, wired_mb, wired_reliable, evicted)
    if total_b is not None and total_b > budget_bytes:
        raise _MemoryPressureError(
            f"UMA memory budget exceeded during {stage}: active+cache {tel['total_mb']} MB > budget {effective_budget_mb} MB",
            telemetry=tel,
        )
    return tel


def _prompt_cache_enabled() -> bool:
    v = os.environ.get("EVR_MLX_PROMPT_CACHE", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _kv_slot_limit() -> int:
    try:
        return max(1, int(os.environ.get("EVR_MLX_KV_SLOTS", "4")))
    except ValueError:
        return 4


def _slot_key(session_id: Optional[str], messages: List[Dict[str, Any]]) -> str:
    sid = (session_id or "").strip()
    if sid and sid != "default":
        return "sid:" + sid
    sys_prefix = ""
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "system":
            sys_prefix = str(m.get("content") or "")[:4096]
            break
    if not sys_prefix:
        return "default"
    return "sys:" + hashlib.sha256(sys_prefix.encode("utf-8")).hexdigest()[:16]


def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    formatted = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        item = dict(m)
        if item.get("content") is None:
            item["content"] = ""
        if item.get("tool_calls") and not item["content"]:
            item["content"] = json.dumps({"tool_calls": item["tool_calls"]}, sort_keys=True, ensure_ascii=False)
        formatted.append(item)
    return formatted


def _inject_tools(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    formatted = _normalize_messages(messages)
    if not tools:
        return formatted
    # sort_keys=True keeps serialized tool schemas byte-identical across turns
    # so KV prompt caches match on the system prefix.
    tool_instruction = (
        "\n\nAvailable tools (use strictly when needed):\n"
        f"{json.dumps(tools, separators=(',', ':'), sort_keys=True, ensure_ascii=False)}\n"
        'To call a tool, respond with ONLY a JSON object: {"tool":"<name>","arguments":{<args>}}\n'
        "When you do NOT need a tool (or after receiving tool results), reply directly in natural plain text — never wrap normal replies in JSON.\n"
    )
    if formatted and formatted[0].get("role") == "system":
        formatted[0]["content"] = str(formatted[0].get("content", "")) + tool_instruction
    else:
        formatted.insert(0, {"role": "system", "content": tool_instruction})
    return formatted


def _format_prompt(tokenizer: Any, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        if tools:
            # Prefer native chat template tool schemas (Qwen3 / Qwen3.5 / Qwen2.5).
            for extra in ({"tools": tools, "enable_thinking": False}, {"tools": tools}):
                try:
                    return tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, **extra
                    )
                except Exception:
                    continue
            messages = _inject_tools(messages, tools)
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        except Exception:
            pass
    elif tools:
        messages = _inject_tools(messages, tools)
    lines = [f"{str(m.get('role', 'user')).upper()}: {m.get('content', '')}" for m in messages]
    lines.append("ASSISTANT:")
    return "\n".join(lines)


def _format_vlm_prompt(processor: Any, config: Any, messages: List[Dict[str, Any]]) -> str:
    from mlx_vlm.prompt_utils import apply_chat_template

    try:
        return apply_chat_template(
            processor, config, messages, num_images=0, enable_thinking=False
        )
    except TypeError:
        return apply_chat_template(processor, config, messages, num_images=0)


def _try_parse_relaxed_tool_obj(raw: str) -> Optional[Dict[str, Any]]:
    """Parse a tool-call JSON object tolerating literal control chars and up to 2 missing closing braces."""
    cand = raw.strip()
    if not cand.startswith("{"):
        return None
    for suffix in ("", "}", "}}", '"}', '"}}'):
        try:
            obj = json.loads(cand + suffix, strict=False)
            if isinstance(obj, dict) and (obj.get("name") or obj.get("tool") or obj.get("tool_calls")):
                return obj
        except Exception:
            continue
    return None


def _extract_tool_calls(text: str) -> List[Dict[str, Any]]:
    tool_calls: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder(strict=False)

    def _append_from_obj(obj: Dict[str, Any]) -> None:
        if isinstance(obj.get("tool_calls"), list):
            for entry in obj["tool_calls"]:
                if not isinstance(entry, dict):
                    continue
                fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
                fname = fn.get("name") or fn.get("tool")
                fargs = fn.get("arguments", {})
                if isinstance(fargs, str):
                    try:
                        fargs = json.loads(fargs, strict=False)
                    except Exception:
                        continue
                if isinstance(fname, str) and isinstance(fargs, dict):
                    tool_calls.append({
                        "id": _new_tool_call_id(),
                        "type": "function",
                        "function": {"name": fname, "arguments": json.dumps(fargs, ensure_ascii=False)},
                    })
        else:
            name = obj.get("tool") or obj.get("name")
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args, strict=False)
                except Exception:
                    args = None
            if args is None and "tool" in obj:
                args = {k: v for k, v in obj.items() if k not in ("tool", "name", "type", "id")}
            if isinstance(name, str) and isinstance(args, dict):
                tool_calls.append({
                    "id": _new_tool_call_id(),
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                })

    idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                _append_from_obj(obj)
            idx = end_idx
        except Exception:
            idx = brace + 1

    # Recovery pass: truncated <tool_call>{...}</tool_call> or fenced JSON missing 1-2 closing braces/quotes.
    if not tool_calls:
        for pat in (
            re.compile(r"<tool_call>\s*(\{.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE),
            re.compile(r"```(?:json)?\s*(\{.*?)\s*```", re.DOTALL | re.IGNORECASE),
        ):
            for raw in pat.findall(text):
                obj = _try_parse_relaxed_tool_obj(raw)
                if obj is not None:
                    _append_from_obj(obj)

    xml_call = re.compile(
        r"<tool_call>\s*<function=([A-Za-z0-9_]+)>(.*?)</function>\s*</tool_call>",
        re.DOTALL | re.IGNORECASE,
    )
    xml_param = re.compile(r"<parameter=([A-Za-z0-9_]+)>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
    for name, body in xml_call.findall(text):
        arguments: Dict[str, Any] = {}
        for key, value in xml_param.findall(body):
            val = html.unescape(value.strip())
            try:
                arguments[key] = json.loads(val)
            except json.JSONDecodeError:
                arguments[key] = val
        tool_calls.append({
            "id": _new_tool_call_id(),
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        })

    g4_pat = re.compile(
        r'(?:<\|tool_call>|<tool_call>)\s*call:([A-Za-z0-9_]+)(\{.*?\})\s*(?:<tool_call\|>|<\|tool_call\|>|</tool_call>)',
        re.DOTALL,
    )
    for name, raw_args in g4_pat.findall(text):
        normalized = raw_args.replace('<|"|>', '"')
        normalized = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', normalized)
        try:
            parsed = json.loads(normalized)
            if isinstance(parsed, dict):
                tool_calls.append({
                    "id": _new_tool_call_id(),
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(parsed, ensure_ascii=False)},
                })
        except Exception:
            pass

    harmony_pat = re.compile(
        r"<\|channel\|>commentary\s+to=functions\.([A-Za-z0-9_]+)(?:[^<]*<\|constrain\|>\w+)?\s*<\|message\|>\s*(\{.*?\})(?:<\|call\|>|<\|end\|>|$)",
        re.DOTALL,
    )
    for name, raw_args in harmony_pat.findall(text):
        obj = _try_parse_relaxed_tool_obj(raw_args)
        if obj is None:
            try:
                parsed = json.loads(raw_args.strip(), strict=False)
                obj = parsed if isinstance(parsed, dict) else None
            except Exception:
                obj = None
        if isinstance(obj, dict):
            tool_calls.append({
                "id": _new_tool_call_id(),
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(obj, ensure_ascii=False)},
            })
    return tool_calls


_HARMONY_SPECIAL_RE = re.compile(
    r"<\|(?:start|end|return|call|channel|message|constrain)\|>"
)


def _strip_reasoning_and_harmony(raw_output: str) -> str:
    """Strip <think>, Gemma thought, and GPT-OSS Harmony control channels cleanly."""
    cleaned = re.sub(
        r"(?:<think>.*?</think>|<\|channel>thought.*?<channel\|>)",
        "",
        raw_output,
        flags=re.DOTALL,
    )
    final_marker = "<|channel|>final<|message|>"
    if final_marker in cleaned:
        cleaned = cleaned.rsplit(final_marker, 1)[-1]
        cleaned = re.split(r"<\|(?:return|end|start)\|>", cleaned, maxsplit=1)[0]
    elif "<|channel|>analysis<|message|>" in cleaned:
        cleaned = re.sub(
            r"<\|channel\|>analysis<\|message\|>.*?(?:<\|end\|>|$)",
            "",
            cleaned,
            flags=re.DOTALL,
        )
        cleaned = re.sub(
            r"<\|start\|>assistant<\|channel\|>[A-Za-z0-9_]+(?:[^<]*)<\|message\|>",
            "",
            cleaned,
            flags=re.DOTALL,
        )
    cleaned = _HARMONY_SPECIAL_RE.sub("", cleaned).strip()
    return cleaned


def _has_degenerate_repetition(acc: str, gen_ids: List[int]) -> bool:
    """Detect runaway token/character repetition loops so corrupted generations abort early."""
    if len(gen_ids) >= 16 and len(set(gen_ids[-16:])) == 1:
        return True
    if len(gen_ids) >= 24 and len(set(gen_ids[-24:])) <= 2:
        return True
    if len(acc) >= 64:
        tail = acc[-64:]
        unique_chars = set(tail)
        # Avoid false-positive aborts on Markdown table separators or code comment banners.
        formatting_chars = set("|-=_~#*: \t\n")
        if len(unique_chars) <= 3 and not unique_chars.issubset(formatting_chars):
            return True
        if len(acc) >= 160 and len(set(acc[-160:])) <= 3:
            return True
    return False


def _trim_repetitive_tail(text: str) -> str:
    return re.sub(r"([….!?\-_=~])\1{11,}$", "", text).rstrip()


def _new_vlm_cache_state() -> Any:
    if not _prompt_cache_enabled():
        return None
    try:
        from mlx_vlm.generate import PromptCacheState

        return PromptCacheState()
    except Exception:
        return None


def _is_vlm_model_dir(model_path: str) -> bool:
    cfg_path = os.path.join(model_path, "config.json")
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        return isinstance(cfg, dict) and ("vision_config" in cfg or "vision_tower" in cfg)
    except Exception:
        return False


def _load_model(model_path: str) -> _LoadedModel:
    """Load an MLX model once using only mlx_lm OR mlx_vlm (never both in one process)."""
    if _is_vlm_model_dir(model_path):
        from mlx_vlm import load

        model, processor = load(model_path)
        return _LoadedModel(
            kind="vlm",
            model=model,
            tok=processor,
            vlm_cache_state=_new_vlm_cache_state(),
        )
    from mlx_lm import load

    model, tokenizer = load(model_path)
    return _LoadedModel(kind="lm", model=model, tok=tokenizer)


def _as_loaded(loaded: Any) -> _LoadedModel:
    if isinstance(loaded, _LoadedModel):
        return loaded
    kind, model, tok = loaded
    return _LoadedModel(kind=kind, model=model, tok=tok)


def _common_prefix_len(a: List[int], b: List[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class _DeltaFilter:
    """Streams plain-text deltas while suppressing <think>/Harmony analysis blocks and tool-call payloads."""

    _THINK_OPEN = (
        "<think>",
        "<|channel>thought",
        "<|channel|>analysis<|message|>",
        "<|channel|>analysis",
    )
    _THINK_CLOSE = (
        "</think>",
        "<channel|>",
        "<|channel|>final<|message|>",
    )
    _TOOL_MARKERS = ("<tool_call", "<|tool_call", "<|channel|>commentary")
    _HOLD_PREFIXES = (
        "<think>",
        "<|channel>thought",
        "<|channel|>analysis<|message|>",
        "<|channel|>commentary",
        "<|channel|>final<|message|>",
        "<tool_call",
        "<|tool_call",
        "\nUSER:",
        "\nSYSTEM:",
        "\nASSISTANT:",
        "\nUser:",
        "\nSystem:",
        "\nAssistant:",
    )

    def __init__(self, emit: Callable[[str], None], tools_enabled: bool) -> None:
        self._emit = emit
        self._tools_enabled = tools_enabled
        self._buf = ""
        self._in_think = False
        self._suppressed = False
        self._emitted_any = False

    def _send(self, text: str) -> None:
        if text:
            self._emitted_any = True
            self._emit(text)

    def _safe_split(self, text: str) -> Tuple[str, str]:
        """Return (safe_to_emit, hold_back_tail) without splitting potential markers."""
        hold = 0
        max_check = min(len(text), 32)
        for k in range(1, max_check + 1):
            tail = text[-k:]
            for marker in self._HOLD_PREFIXES:
                if marker.startswith(tail):
                    hold = max(hold, k)
                    break
        if hold == 0:
            return text, ""
        return text[:-hold], text[-hold:]

    def feed(self, piece: str) -> None:
        if self._suppressed or not piece:
            return
        self._buf += piece
        while self._buf:
            if self._in_think:
                end_idx = -1
                end_len = 0
                for closer in self._THINK_CLOSE:
                    pos = self._buf.find(closer)
                    if pos != -1 and (end_idx == -1 or pos < end_idx):
                        end_idx = pos
                        end_len = len(closer)
                if end_idx == -1:
                    if len(self._buf) > 32:
                        self._buf = self._buf[-32:]
                    return
                self._buf = self._buf[end_idx + end_len :]
                self._in_think = False
                continue

            # Check for <think> open
            open_idx = -1
            open_len = 0
            for opener in self._THINK_OPEN:
                pos = self._buf.find(opener)
                if pos != -1 and (open_idx == -1 or pos < open_idx):
                    open_idx = pos
                    open_len = len(opener)
            if open_idx != -1:
                self._send(self._buf[:open_idx])
                self._buf = self._buf[open_idx + open_len :]
                self._in_think = True
                continue

            # Check for tool-call payload start when tools are active
            if self._tools_enabled:
                tool_idx = -1
                for marker in self._TOOL_MARKERS:
                    pos = self._buf.find(marker)
                    if pos != -1 and (tool_idx == -1 or pos < tool_idx):
                        tool_idx = pos
                if tool_idx != -1:
                    self._send(self._buf[:tool_idx])
                    self._buf = ""
                    self._suppressed = True
                    return
                if not self._emitted_any:
                    stripped = self._buf.lstrip()
                    if not stripped:
                        return
                    if stripped.startswith("{") or stripped.startswith("```"):
                        self._buf = ""
                        self._suppressed = True
                        return

            safe, tail = self._safe_split(self._buf)
            self._send(safe)
            self._buf = tail
            return

    def flush(self, stop_markers: Tuple[str, ...]) -> None:
        if self._suppressed or self._in_think or not self._buf:
            self._buf = ""
            return
        rem = self._buf
        self._buf = ""
        for marker in stop_markers:
            pos = rem.find(marker)
            if pos != -1:
                rem = rem[:pos]
        self._send(rem)


def _generate_lm(
    loaded: _LoadedModel,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    temp: float,
    tools: Optional[List[Dict[str, Any]]] = None,
    slot_key: str = "default",
    stream_cb: Optional[Callable[[str], None]] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
) -> _GenOutput:
    from mlx_lm import generate

    prompt = _format_prompt(loaded.tok, messages, tools=tools)
    kwargs: Dict[str, Any] = {"max_tokens": max_tokens}
    mlx_lm_mod = sys.modules.get("mlx_lm")
    sample_utils_mod = sys.modules.get("mlx_lm.sample_utils")
    if sample_utils_mod is None and hasattr(mlx_lm_mod, "__path__"):
        try:
            import mlx_lm.sample_utils as sample_utils_mod  # type: ignore[no-redef]
        except Exception:
            sample_utils_mod = None
    if sample_utils_mod is not None:
        make_sampler = getattr(sample_utils_mod, "make_sampler", None)
        if callable(make_sampler):
            sampler_kwargs: Dict[str, Any] = {"temp": temp}
            if top_p is not None and 0.0 < top_p <= 1.0:
                sampler_kwargs["top_p"] = top_p
            if top_k is not None and top_k > 0:
                sampler_kwargs["top_k"] = top_k
            try:
                kwargs["sampler"] = make_sampler(**sampler_kwargs)
            except TypeError:
                kwargs["sampler"] = make_sampler(temp=temp)
        effective_rep_penalty = 1.05 if repetition_penalty is None else repetition_penalty
        make_lp = getattr(sample_utils_mod, "make_logits_processors", None)
        if effective_rep_penalty > 1.0 and callable(make_lp):
            try:
                kwargs["logits_processors"] = make_lp(
                    repetition_penalty=effective_rep_penalty
                )
            except Exception:
                pass

    if _prompt_cache_enabled() and hasattr(loaded.tok, "encode"):
        slot = loaded.lm_slots.get(slot_key)
        if slot is None:
            while len(loaded.lm_slots) >= _kv_slot_limit():
                loaded.lm_slots.popitem(last=False)
            slot = _KVSlot()
            loaded.lm_slots[slot_key] = slot
        else:
            loaded.lm_slots.move_to_end(slot_key)
        try:
            from mlx_lm import stream_generate
            from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

            def _cache_offset(cache: Any) -> Optional[int]:
                if not cache:
                    return None
                offsets = []
                for layer in cache:
                    off = getattr(layer, "offset", None)
                    if isinstance(off, int):
                        offsets.append(off)
                if not offsets:
                    return None
                first = offsets[0]
                if any(o != first for o in offsets):
                    return -1
                return first

            token_ids = list(loaded.tok.encode(prompt))
            cached_tokens = 0
            cur_offset = _cache_offset(slot.cache)
            effective_offset = cur_offset if cur_offset is not None else len(slot.tokens)
            if (
                slot.cache is not None
                and slot.tokens
                and cur_offset != -1
                and effective_offset == len(slot.tokens)
                and len(token_ids) > 1
            ):
                lcp = _common_prefix_len(slot.tokens, token_ids)
                # Keep at least 1 suffix token so the model produces next-token logits.
                if lcp >= len(token_ids):
                    lcp = len(token_ids) - 1
                if lcp > 0 and can_trim_prompt_cache(slot.cache):
                    trim_amount = effective_offset - lcp
                    if trim_amount > 0:
                        trim_prompt_cache(slot.cache, trim_amount)
                    post_offset = _cache_offset(slot.cache)
                    if post_offset is None or post_offset == lcp:
                        cached_tokens = lcp
                    else:
                        slot.cache = make_prompt_cache(loaded.model)
                        slot.tokens = []
                else:
                    slot.cache = make_prompt_cache(loaded.model)
                    slot.tokens = []
            else:
                slot.cache = make_prompt_cache(loaded.model)
                slot.tokens = []

            suffix_ids = token_ids[cached_tokens:]
            pieces: List[str] = []
            gen_ids: List[int] = []
            acc = ""
            stop_markers = ("\nUSER:", "\nSYSTEM:", "\nASSISTANT:", "\nUser:", "\nSystem:", "\nAssistant:")
            tool_end_markers = ("</tool_call>", "<tool_call|>", "<|tool_call|>")
            stopped_early = False
            delta_filter = _DeltaFilter(stream_cb, tools_enabled=bool(tools)) if stream_cb is not None else None
            stream_kwargs = dict(kwargs)
            try:
                import inspect
                sg_params = inspect.signature(stream_generate).parameters
                raw_prefill = os.environ.get("EVR_MLX_PREFILL_STEP_SIZE", "2048").strip()
                if "prefill_step_size" in sg_params and raw_prefill:
                    val = int(raw_prefill)
                    if val > 0:
                        stream_kwargs["prefill_step_size"] = val
                raw_kv = os.environ.get("EVR_MLX_KV_BITS", "").strip()
                if "kv_bits" in sg_params and raw_kv:
                    kv_val = int(raw_kv)
                    if kv_val in (4, 8):
                        stream_kwargs["kv_bits"] = kv_val
            except Exception:
                pass
            for resp in stream_generate(
                loaded.model,
                loaded.tok,
                prompt=suffix_ids,
                prompt_cache=slot.cache,
                **stream_kwargs,
            ):
                if _is_cancelled():
                    slot.cache = None
                    slot.tokens = []
                    raise _GenerationCancelledError("generation cancelled by foreground preemption")
                piece = getattr(resp, "text", "")
                pieces.append(piece)
                acc += piece
                tok_id = getattr(resp, "token", None)
                if isinstance(tok_id, int):
                    gen_ids.append(tok_id)
                if _has_degenerate_repetition(acc, gen_ids):
                    acc = _trim_repetitive_tail(acc)
                    stopped_early = True
                    break
                hit_pos = -1
                for marker in stop_markers:
                    pos = acc.find(marker)
                    if pos > 0 and (hit_pos == -1 or pos < hit_pos):
                        hit_pos = pos
                if hit_pos != -1:
                    acc = acc[:hit_pos]
                    stopped_early = True
                    break
                if delta_filter is not None and piece:
                    delta_filter.feed(piece)
                if tools and any(m in acc for m in tool_end_markers):
                    stopped_early = True
                    break
            if delta_filter is not None:
                delta_filter.flush(stop_markers)

            new_offset = _cache_offset(slot.cache)
            full_seq = token_ids + gen_ids
            if full_seq:
                if new_offset is None:
                    slot.tokens = full_seq
                elif 0 < new_offset <= len(full_seq):
                    slot.tokens = full_seq[:new_offset]
                else:
                    slot.cache = None
                    slot.tokens = []
            else:
                slot.cache = None
                slot.tokens = []
            return _GenOutput(
                text=acc.strip(),
                prompt_tokens=len(token_ids),
                completion_tokens=len(gen_ids),
                cached_tokens=cached_tokens,
                truncated=(not stopped_early and max_tokens > 0 and len(gen_ids) >= max_tokens),
            )
        except _GenerationCancelledError:
            slot.cache = None
            slot.tokens = []
            raise
        except Exception:
            slot.cache = None
            slot.tokens = []

    text = str(generate(loaded.model, loaded.tok, prompt=prompt, verbose=False, **kwargs)).strip()
    for marker in ("\nUSER:", "\nSYSTEM:", "\nASSISTANT:", "\nUser:", "\nSystem:", "\nAssistant:"):
        pos = text.find(marker)
        if pos > 0:
            text = text[:pos].strip()
    return _GenOutput(text=text)


def _generate_vlm(
    loaded: _LoadedModel,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    temp: float,
    slot_key: str = "default",
) -> _GenOutput:
    from mlx_vlm import generate

    prompt = _format_vlm_prompt(loaded.tok, loaded.model.config, messages)
    gen_kwargs: Dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temp,
        "verbose": False,
    }
    cache_state = None
    if _prompt_cache_enabled():
        cache_state = loaded.vlm_slots.get(slot_key)
        if cache_state is None:
            while len(loaded.vlm_slots) >= _kv_slot_limit():
                loaded.vlm_slots.popitem(last=False)
            if slot_key == "default" and loaded.vlm_cache_state is not None:
                cache_state = loaded.vlm_cache_state
            else:
                cache_state = _new_vlm_cache_state()
            if cache_state is not None:
                loaded.vlm_slots[slot_key] = cache_state
                if slot_key == "default":
                    loaded.vlm_cache_state = cache_state
        else:
            loaded.vlm_slots.move_to_end(slot_key)
    use_cache = cache_state is not None
    if use_cache:
        gen_kwargs["prompt_cache_state"] = cache_state
    try:
        out = generate(loaded.model, loaded.tok, prompt, **gen_kwargs)
    except Exception:
        if not use_cache:
            raise
        fresh = _new_vlm_cache_state()
        if fresh is not None:
            loaded.vlm_slots[slot_key] = fresh
            if slot_key == "default":
                loaded.vlm_cache_state = fresh
            gen_kwargs["prompt_cache_state"] = fresh
        else:
            loaded.vlm_slots.pop(slot_key, None)
            if slot_key == "default":
                loaded.vlm_cache_state = None
            gen_kwargs.pop("prompt_cache_state", None)
        out = generate(loaded.model, loaded.tok, prompt, **gen_kwargs)

    text = str(getattr(out, "text", out)).strip()
    gen_tokens = int(getattr(out, "generation_tokens", 0) or 0)
    return _GenOutput(
        text=text,
        prompt_tokens=int(getattr(out, "prompt_tokens", 0) or 0),
        completion_tokens=gen_tokens,
        cached_tokens=int(getattr(out, "cached_tokens", 0) or 0),
        truncated=(max_tokens > 0 and gen_tokens >= max_tokens),
    )


def _generate_loaded_detail(
    loaded: Any,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    temp: float,
    tools: Optional[List[Dict[str, Any]]] = None,
    slot_key: str = "default",
    stream_cb: Optional[Callable[[str], None]] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
) -> _GenOutput:
    holder = _as_loaded(loaded)
    if holder.kind == "lm":
        return _generate_lm(
            holder,
            messages,
            max_tokens,
            temp,
            tools=tools,
            slot_key=slot_key,
            stream_cb=stream_cb,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
    return _generate_vlm(holder, _inject_tools(messages, tools), max_tokens, temp, slot_key=slot_key)


def _generate_loaded(loaded: Any, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    return _generate_loaded_detail(loaded, messages, max_tokens, temp).text


def _generate_mlx_lm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    return _generate_loaded(_load_model(model_path), messages, max_tokens, temp)


def _generate_mlx_vlm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    return _generate_loaded(_load_model(model_path), messages, max_tokens, temp)


def _respond(
    loaded: Any,
    req: Dict[str, Any],
    default_max_tokens: int,
    stream_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    if req.get("operation") != "chat":
        return {"error": f"unsupported operation: {req.get('operation')}"}
    max_tokens = int(req.get("max_tokens") or default_max_tokens)
    temp = float(req["temperature"]) if req.get("temperature") is not None else 0.2
    top_p = float(req["top_p"]) if req.get("top_p") is not None else None
    top_k = int(req["top_k"]) if req.get("top_k") is not None else None
    repetition_penalty = (
        float(req["repetition_penalty"]) if req.get("repetition_penalty") is not None else None
    )
    raw_messages = _normalize_messages(req.get("messages") or [])
    tools = req.get("tools")
    slot_key = _slot_key(req.get("session_id"), raw_messages)
    holder = _as_loaded(loaded)
    pre_mem: Optional[Dict[str, Any]] = None
    post_mem: Optional[Dict[str, Any]] = None
    try:
        pre_mem = _enforce_memory_budget(
            "pre_generation", loaded=holder, protected_key=slot_key, cancelled=_is_cancelled
        )
    except _MemoryPressureError as exc:
        return {
            "error": str(exc),
            "code": exc.code,
            "http_status": exc.http_status,
            "memory": exc.telemetry,
        }
    if _is_cancelled():
        return {"error": "generation cancelled by foreground preemption", "code": "cancelled", "http_status": 499}
    prev_active = holder.active_slot_key
    holder.active_slot_key = slot_key
    try:
        gen = _generate_loaded_detail(
            holder,
            raw_messages,
            max_tokens,
            temp,
            tools=tools,
            slot_key=slot_key,
            stream_cb=stream_cb,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
    except _GenerationCancelledError as exc:
        return {"error": str(exc), "code": "cancelled", "http_status": 499}
    finally:
        holder.active_slot_key = prev_active
        try:
            post_mem = _enforce_memory_budget("post_generation", loaded=holder, protected_key=None)
        except _MemoryPressureError as exc:
            post_mem = exc.telemetry
    messages = raw_messages
    raw_output = gen.text
    tool_calls = _extract_tool_calls(raw_output)
    cleaned = _strip_reasoning_and_harmony(raw_output)
    content = cleaned or _HARMONY_SPECIAL_RE.sub("", raw_output).strip()
    if not tool_calls:
        tool_calls = _extract_tool_calls(content)
    prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
    prompt_tokens = gen.prompt_tokens if gen.prompt_tokens > 0 else max(1, (prompt_chars + 3) // 4)
    completion_tokens = (
        gen.completion_tokens
        if gen.completion_tokens > 0
        else (max(1, (len(raw_output) + 3) // 4) if raw_output else 0)
    )
    resp: Dict[str, Any] = {
        "content": "" if tool_calls else content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    if gen.truncated:
        resp["truncated"] = True
    if gen.cached_tokens > 0:
        resp["cached_tokens"] = gen.cached_tokens
    if tool_calls:
        resp["tool_calls"] = tool_calls
    if post_mem is not None:
        resp["memory"] = post_mem
    elif pre_mem is not None:
        resp["memory"] = pre_mem
    return resp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local MLX model path or HF repo ID")
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--persistent", action="store_true",
                        help="load once and serve JSON-lines requests until stdin EOF (evrd-managed worker)")
    args = parser.parse_args()

    if args.persistent:
        import contextlib

        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, _handle_cancel_signal)
        try:
            _reset_cancel()
            _enforce_memory_budget("pre_load")
            with contextlib.redirect_stdout(sys.stderr):
                loaded = _load_model(args.model)
            load_mem = _enforce_memory_budget("post_load", loaded=_as_loaded(loaded))
        except _MemoryPressureError as exc:
            sys.stdout.write(json.dumps({
                "error": str(exc),
                "code": exc.code,
                "http_status": exc.http_status,
                "memory": exc.telemetry,
            }) + "\n")
            sys.stdout.flush()
            print(f"mlx load refused for {args.model}: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"mlx load failed for {args.model}: {exc}", file=sys.stderr)
            return 1
        sys.stdout.write(json.dumps({"ready": True, "memory": load_mem}) + "\n")
        sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            _reset_cancel()
            streaming = False
            try:
                req = json.loads(line)
                streaming = bool(req.get("stream"))
                stream_cb = None
                if streaming:
                    def _emit_delta(delta: str) -> None:
                        sys.stdout.write(json.dumps({"delta": delta, "done": False}) + "\n")
                        sys.stdout.flush()
                    stream_cb = _emit_delta
                resp = _respond(loaded, req, args.max_tokens, stream_cb=stream_cb)
            except Exception as exc:
                resp = {"error": f"mlx generation failed: {exc}"}
            if streaming:
                resp["done"] = True
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        return 0

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1

    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1

    try:
        _enforce_memory_budget("pre_load")
        loaded = _load_model(args.model)
        _enforce_memory_budget("post_load", loaded=_as_loaded(loaded))
        resp = _respond(loaded, req, args.max_tokens)
    except _MemoryPressureError as exc:
        print(json.dumps({
            "error": str(exc),
            "code": exc.code,
            "http_status": exc.http_status,
            "memory": exc.telemetry,
        }))
        print(f"mlx memory guard refused {args.model}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"mlx generation failed for {args.model}: {exc}", file=sys.stderr)
        return 1
    if resp.get("error"):
        print(resp["error"], file=sys.stderr)
        return 1
    print(json.dumps(resp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
