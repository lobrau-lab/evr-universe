#!/usr/bin/env python3
"""Command-provider adapter for native compiled .evrbin EVR models in evrd."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

EVR_ROOT = Path(__file__).resolve().parent.parent.parent
if str(EVR_ROOT) not in sys.path:
    sys.path.insert(0, str(EVR_ROOT))

from evr.chat import clean_generated_text, load_lib, prepare_prompt, sample_next, stop_token_ids
from evr.export_evrbin import load_evrbin_metadata
from evr.neuroplastic import AdapterBank, MemoryStore, NeuroplasticRouter
from evr.router import EVRRouteClassifier
from evr.tokenizer import ByteBPETokenizer


def _extract_last_user_text(messages: List[Dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, dict) and str(msg.get("role", "")).strip().lower() == "user":
            content = str(msg.get("content") or "").strip()
            if content:
                return content
    return ""


def _extract_tool_calls(text: str) -> List[Dict[str, Any]]:
    tool_calls: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                name = obj.get("tool") or obj.get("name")
                args = obj.get("arguments")
                if isinstance(name, str) and isinstance(args, dict):
                    tool_calls.append({
                        "id": f"call_{len(tool_calls) + 1}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                    })
            idx = end_idx
        except Exception:
            idx = brace + 1
    return tool_calls


def assess_generated_text(text: str) -> str | None:
    """Return a diagnostic when a checkpoint emits an obviously unusable answer.

    This is deliberately conservative: it catches empty/control-token output,
    empty JSON containers, and short repeated-token loops.  It does not try to
    judge factual quality or style.  The production launcher enables this gate
    so a broken checkpoint cannot be advertised as a successful chat response.
    """
    normalized = " ".join(text.split())
    if not normalized:
        return "empty_output"
    if normalized in {"[]", "{}", "null", "..."}:
        return "placeholder_output"
    words = normalized.split()
    if len(words) >= 4 and len(set(words)) == 1:
        return "repeated_token_loop"
    if normalized.startswith("{\""):
        try:
            parsed = json.loads(normalized)
        except json.JSONDecodeError:
            return "malformed_tool_fragment"
        if isinstance(parsed, dict) and (parsed.get("tool") or parsed.get("name")) and not parsed.get("arguments"):
            return "incomplete_tool_call"
    if normalized.startswith("{\"action\":\"send_osc"):
        return "malformed_tool_fragment"
    return None


def _build_evr_token_stream(
    messages: List[Dict[str, Any]],
    tok: ByteBPETokenizer,
    router: NeuroplasticRouter | None,
    max_context_tokens: int = 32768,
    tools: List[Dict[str, Any]] | None = None,
) -> List[int]:
    """Encode full system + multi-turn conversation + tool schemas for EVR, trimming oldest middle turns if > max_context_tokens."""
    sys_parts: List[str] = []
    turns: List[tuple[str, str]] = []
    clipped = False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if len(content) > max_context_tokens:
            # Every token costs at least one byte, so clipping here bounds the
            # O(merges x bytes) BPE pass instead of running it on a huge paste.
            content = content[-max_context_tokens:]
            clipped = True
        if role == "system":
            sys_parts.append(content)
        elif role == "assistant":
            turns.append(("assistant", content))
        elif role == "tool":
            tool_name = str(msg.get("name") or "tool").strip()
            turns.append(("user", f"[Tool Result: {tool_name}]\n{content}"))
        else:
            turns.append(("user", content))

    if tools:
        sys_parts.append(
            "Available tools (use strictly when needed):\n```json\n"
            + json.dumps(tools, ensure_ascii=False)
            + '\n```\nTo call a tool, respond with ONLY a JSON object in this format:\n{"tool": "<name>", "arguments": {<args>}}'
        )

    if turns and turns[-1][0] == "user" and router is not None:
        routed_text, _ = prepare_prompt(turns[-1][1], router)
        turns[-1] = ("user", routed_text)

    sys_tokens: List[int] = []
    if sys_parts:
        sys_tokens = tok.encode("<|sys|>") + tok.encode_untrusted_text("\n\n".join(sys_parts)) + tok.encode("<|eom|>")

    encoded_turns: List[List[int]] = []
    for role, content in turns:
        tag = "<|evr|>" if role == "assistant" else "<|usr|>"
        encoded_turns.append(tok.encode(tag) + tok.encode_untrusted_text(content) + tok.encode("<|eom|>"))

    suffix = tok.encode("<|evr|>")
    budget = max(512, max_context_tokens - len(sys_tokens) - len(suffix))
    kept_rev: List[List[int]] = []
    used = 0
    for turn_toks in reversed(encoded_turns):
        if not kept_rev:
            kept_rev.append(turn_toks[-budget:])
            used += len(kept_rev[-1])
        elif used + len(turn_toks) <= budget:
            kept_rev.append(turn_toks)
            used += len(turn_toks)
        else:
            break
    tokens = list(sys_tokens)
    for chunk in reversed(kept_rev):
        tokens.extend(chunk)
    tokens.extend(suffix)
    if clipped or len(kept_rev) != len(encoded_turns):
        print(f"evr adapter: prompt did not fit {max_context_tokens} tokens; "
              "older turns and long message bodies were dropped", file=sys.stderr)
    return tokens


def select_model_path(
    user_text: str,
    *,
    model: str | None = None,
    chat_model: str | None = None,
    code_model: str | None = None,
    router_path: str | None = None,
    allow_fallback: bool = False,
) -> tuple[Path, str, Dict[str, Any] | None]:
    if model:
        return Path(model), user_text, None
    if not chat_model or not code_model or not router_path:
        raise ValueError("provide --model or all of --chat-model, --code-model, and --router")
    r_path = Path(router_path)
    if not r_path.is_file():
        raise FileNotFoundError(f"missing EVR router weights ({r_path}); train with `python -m evr.router train`")
    decision = EVRRouteClassifier.load(r_path).predict(user_text)
    cleaned = user_text
    if decision.get("override"):
        _, _, rest = user_text.strip().partition(" ")
        cleaned = rest.strip() or user_text
    if decision.get("route") not in ("chat", "code"):
        if not allow_fallback:
            raise ValueError(
                f"router confidence {decision.get('confidence')} is below threshold; "
                "prefix the prompt with /chat or /code to choose a model explicitly"
            )
        low = cleaned.lower()
        code_kw = ("python", "go ", "golang", "swift", "metal", "xcode", "bash", "zsh", "sql", "debug", "refactor", "compile", "function", "script", "code")
        fallback_route = "code" if any(k in low for k in code_kw) else "chat"
        decision = dict(decision)
        decision["route"] = fallback_route
        decision["fallback"] = True
    chosen = Path(code_model if decision["route"] == "code" else chat_model)
    return chosen, cleaned, decision


class _LoadedEVR:
    def __init__(self, model_path: Path, lib: Any, state_dir: Path) -> None:
        self.model_path = model_path
        self.lib = lib
        self.handle = None
        meta = load_evrbin_metadata(model_path)["metadata"]
        self.tok = ByteBPETokenizer.from_dict(meta["tokenizer"])
        # Build every fallible dependency before evr_init: a raise after the native
        # handle exists would leak ~13 GB per retry, because close() never runs.
        self.router = None
        if state_dir.exists():
            mem = MemoryStore(state_dir / "memories.sqlite")
            self.router = NeuroplasticRouter(mem, AdapterBank(state_dir))
        if os.getenv("EVR_LOG_ACTIVITY") == "1":
            print(f"[evr] loading {model_path.name}...", file=sys.stderr, flush=True)
        t_load = time.perf_counter()
        err_buf = ctypes.create_string_buffer(512)
        self.handle = lib.evr_init(str(model_path).encode("utf-8"), err_buf, len(err_buf))
        if not self.handle:
            raise RuntimeError(err_buf.value.decode("utf-8", errors="replace"))
        if os.getenv("EVR_LOG_ACTIVITY") == "1":
            print(f"[evr] loaded {model_path.name} in {time.perf_counter() - t_load:.2f}s", file=sys.stderr, flush=True)
        try:
            self.vocab_size = lib.evr_vocab_size(self.handle)
            self.logits = np.zeros((self.vocab_size,), dtype=np.float32)
            self.logits_ptr = self.logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self.stops = stop_token_ids(self.tok)
            if not lib.evr_metal_available(self.handle):
                print(f"evr {model_path.name}: Metal unavailable; native inference is on the "
                      "CPU fallback (build evr/shaders.metallib with make -C evr)", file=sys.stderr)
        except BaseException:
            lib.evr_free(self.handle)
            self.handle = None
            raise

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.evr_free(self.handle)
            self.handle = None

    def generate(self, req: Dict[str, Any], default_max_tokens: int, default_max_context: int) -> Dict[str, Any]:
        if req.get("operation") != "chat":
            return {"error": f"unsupported operation: {req.get('operation')}"}
        messages = req.get("messages") or []
        if not _extract_last_user_text(messages):
            return {"content": ""}
        max_tokens = int(req.get("max_tokens") or default_max_tokens)
        temperature = float(req["temperature"]) if req.get("temperature") is not None else 0.7
        self.lib.evr_reset(self.handle)
        rng = np.random.default_rng(7)
        metal_ok = bool(self.lib.evr_metal_available(self.handle))
        effective_ctx = default_max_context
        effective_tools = req.get("tools")
        effective_max_tokens = max_tokens
        if not metal_ok:
            cpu_ctx = int(os.getenv("EVR_CPU_MAX_CONTEXT", "256"))
            effective_ctx = min(default_max_context, max(64, cpu_ctx))
            effective_max_tokens = min(max_tokens, int(os.getenv("EVR_CPU_MAX_TOKENS", "128")))
            # Skip dumping giant OpenAI tool JSON on CPU fallback so prefill stays under seconds.
            effective_tools = None
            # Keep only the latest user turn on CPU fallback to avoid 2000-token system-prompt timeouts.
            last_user = _extract_last_user_text(messages)
            messages = [{"role": "user", "content": last_user}]
        tokens = _build_evr_token_stream(
            messages,
            self.tok,
            self.router,
            max_context_tokens=effective_ctx,
            tools=effective_tools,
        )
        verbose = os.getenv("EVR_LOG_ACTIVITY") == "1"
        t_prefill = time.perf_counter()
        if verbose:
            print(f"[evr] prefill {len(tokens)} prompt tokens on {self.model_path.name} (metal={metal_ok})...", file=sys.stderr, flush=True)
        for idx_tok, tid in enumerate(tokens, 1):
            if self.lib.evr_step(self.handle, tid, self.logits_ptr, self.vocab_size, None, None) != 0:
                raise RuntimeError("evr_step failed on prompt")
            if verbose and idx_tok % 32 == 0:
                print(f"[evr] prefill {idx_tok}/{len(tokens)} ({time.perf_counter() - t_prefill:.1f}s)", file=sys.stderr, flush=True)
        if verbose:
            print(f"[evr] prefill done in {time.perf_counter() - t_prefill:.2f}s; generating (max_tokens={effective_max_tokens})...", file=sys.stderr, flush=True)
        out_ids: List[int] = []
        seen = set()
        truncated = True
        for step_idx in range(1, effective_max_tokens + 1):
            t_tok = time.perf_counter()
            nxt = sample_next(self.logits, seen, temperature, 40, 0.95, 1.1, rng)
            if nxt in self.stops:
                truncated = False
                if verbose:
                    print(f"[evr] stop token at step {step_idx}", file=sys.stderr, flush=True)
                break
            out_ids.append(nxt)
            seen.add(nxt)
            if self.lib.evr_step(self.handle, nxt, self.logits_ptr, self.vocab_size, None, None) != 0:
                raise RuntimeError("evr_step failed on generation")
            if verbose:
                piece = self.tok.decode([nxt])
                print(f"[evr] tok {step_idx}/{effective_max_tokens} ({time.perf_counter() - t_tok:.2f}s): {piece!r}", file=sys.stderr, flush=True)
        text = clean_generated_text(self.tok.decode(out_ids))
        if os.getenv("EVR_REQUIRE_QUALITY", "0") == "1" and os.getenv("EVR_ALLOW_DEGRADED_OUTPUT", "0") != "1":
            quality_issue = assess_generated_text(text)
            if quality_issue:
                return {
                    "error": f"model output failed quality gate: {quality_issue}",
                    "quality_issue": quality_issue,
                }
        tool_calls = _extract_tool_calls(text)
        resp: Dict[str, Any] = {
            "content": "" if tool_calls else text,
            "prompt_tokens": len(tokens),
            "completion_tokens": len(out_ids),
        }
        if truncated:
            resp["truncated"] = True
        if tool_calls:
            resp["tool_calls"] = tool_calls
        return resp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Path to single .evrbin file")
    parser.add_argument("--chat-model", help="Path to Model A (chat/story/lyrics) .evrbin file")
    parser.add_argument("--code-model", help="Path to Model B (code/app-dev/system) .evrbin file")
    parser.add_argument("--router", default=str(EVR_ROOT / "evr" / "router.npz"), help="Path to router.npz")
    parser.add_argument("--lib", default=str(EVR_ROOT / "evr" / "libevr.dylib"))
    parser.add_argument("--state-dir", default=str(EVR_ROOT / "evr" / "state"))
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument("--persistent", action="store_true",
                        help="load once and serve JSON-lines requests until stdin EOF (evrd-managed worker)")
    args = parser.parse_args()

    lib_path = Path(args.lib)
    if not lib_path.is_file():
        print(f"missing EVR lib ({lib_path})", file=sys.stderr)
        return 1
    lib = load_lib(lib_path)
    state_dir = Path(args.state_dir)

    if args.persistent:
        loaded: _LoadedEVR | None = None
        if args.model:
            loaded = _LoadedEVR(Path(args.model), lib, state_dir)
        sys.stdout.write(json.dumps({"ready": True}) + "\n")
        sys.stdout.flush()
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    messages = req.get("messages") or []
                    user_text = _extract_last_user_text(messages)
                    if req.get("operation") not in (None, "chat"):
                        # Without this an embeddings request has no user text and would
                        # be answered as an empty chat completion instead of failing.
                        resp: Dict[str, Any] = {"error": f"unsupported operation: {req.get('operation')}"}
                    elif not user_text:
                        resp: Dict[str, Any] = {"content": ""}
                    else:
                        model_path, cleaned_user, _ = select_model_path(
                            user_text,
                            model=args.model,
                            chat_model=args.chat_model,
                            code_model=args.code_model,
                            router_path=args.router,
                            allow_fallback=True,
                        )
                        if cleaned_user != user_text:
                            req = dict(req)
                            msgs_copy = [dict(m) if isinstance(m, dict) else m for m in messages]
                            for i in range(len(msgs_copy) - 1, -1, -1):
                                if isinstance(msgs_copy[i], dict) and str(msgs_copy[i].get("role", "")).strip().lower() == "user":
                                    msgs_copy[i]["content"] = cleaned_user
                                    break
                            req["messages"] = msgs_copy
                        if loaded is None or loaded.model_path != model_path:
                            if loaded is not None:
                                loaded.close()
                                loaded = None
                            loaded = _LoadedEVR(model_path, lib, state_dir)
                        resp = loaded.generate(req, args.max_tokens, args.max_context_tokens)
                except Exception as exc:
                    resp = {"error": str(exc)}
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        finally:
            if loaded is not None:
                loaded.close()
        return 0

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1

    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1

    messages = req.get("messages") or []
    user_text = _extract_last_user_text(messages)
    if not user_text:
        print(json.dumps({"content": ""}))
        return 0

    try:
        model_path, cleaned_user, _ = select_model_path(
            user_text,
            model=args.model,
            chat_model=args.chat_model,
            code_model=args.code_model,
            router_path=args.router,
            allow_fallback=True,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if cleaned_user != user_text:
        messages = [dict(m) if isinstance(m, dict) else m for m in messages]
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], dict) and str(messages[i].get("role", "")).strip().lower() == "user":
                messages[i]["content"] = cleaned_user
                break
        req["messages"] = messages

    if not model_path.is_file():
        print(f"missing EVR model ({model_path})", file=sys.stderr)
        return 1

    loaded = _LoadedEVR(model_path, lib, state_dir)
    try:
        resp = loaded.generate(req, args.max_tokens, args.max_context_tokens)
        if resp.get("error"):
            print(resp["error"], file=sys.stderr)
            return 1
        print(json.dumps(resp))
        return 0
    finally:
        loaded.close()


if __name__ == "__main__":
    raise SystemExit(main())
