#!/usr/bin/env python3
"""Command-provider adapter for local MLX / MLX-VLM models in evrd."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import html
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class _LoadedModel:
    kind: str
    model: Any
    tok: Any
    vlm_cache_state: Any = None
    lm_cache: Any = None
    lm_cached_tokens: List[int] = field(default_factory=list)


@dataclass
class _GenOutput:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


def _prompt_cache_enabled() -> bool:
    v = os.environ.get("EVR_MLX_PROMPT_CACHE", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _inject_tools(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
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


def _format_prompt(tokenizer: Any, messages: List[Dict[str, Any]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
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
                if args is None and "tool" in obj:
                    args = {}
                if isinstance(name, str) and isinstance(args, dict):
                    tool_calls.append({
                        "id": f"call_{len(tool_calls) + 1}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                    })
            idx = end_idx
        except Exception:
            idx = brace + 1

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
            "id": f"call_{len(tool_calls) + 1}",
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
                    "id": f"call_{len(tool_calls) + 1}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(parsed, ensure_ascii=False)},
                })
        except Exception:
            pass
    return tool_calls


def _new_vlm_cache_state() -> Any:
    if not _prompt_cache_enabled():
        return None
    try:
        from mlx_vlm.generate import PromptCacheState

        return PromptCacheState()
    except Exception:
        return None


def _load_model(model_path: str) -> _LoadedModel:
    """Load an MLX model once and attach a persistent KV prompt cache."""
    try:
        from mlx_lm import load

        model, tokenizer = load(model_path)
        return _LoadedModel(kind="lm", model=model, tok=tokenizer)
    except Exception:
        from mlx_vlm import load

        model, processor = load(model_path)
        return _LoadedModel(
            kind="vlm",
            model=model,
            tok=processor,
            vlm_cache_state=_new_vlm_cache_state(),
        )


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


def _generate_lm(loaded: _LoadedModel, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> _GenOutput:
    from mlx_lm import generate

    prompt = _format_prompt(loaded.tok, messages)
    kwargs: Dict[str, Any] = {"max_tokens": max_tokens}
    try:
        from mlx_lm.sample_utils import make_sampler

        kwargs["sampler"] = make_sampler(temp=temp)
    except Exception:
        pass

    if _prompt_cache_enabled() and hasattr(loaded.tok, "encode"):
        try:
            from mlx_lm import stream_generate
            from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

            def _cache_offset(cache: Any) -> Optional[int]:
                if not cache:
                    return None
                off = getattr(cache[0], "offset", None)
                return int(off) if isinstance(off, int) else None

            token_ids = list(loaded.tok.encode(prompt))
            cached_tokens = 0
            cur_offset = _cache_offset(loaded.lm_cache)
            if (
                loaded.lm_cache is not None
                and loaded.lm_cached_tokens
                and cur_offset is not None
                and cur_offset == len(loaded.lm_cached_tokens)
                and len(token_ids) > 1
            ):
                lcp = _common_prefix_len(loaded.lm_cached_tokens, token_ids)
                # Keep at least 1 suffix token so the model produces next-token logits.
                if lcp >= len(token_ids):
                    lcp = len(token_ids) - 1
                if lcp > 0 and can_trim_prompt_cache(loaded.lm_cache):
                    trim_amount = cur_offset - lcp
                    if trim_amount > 0:
                        trim_prompt_cache(loaded.lm_cache, trim_amount)
                    if _cache_offset(loaded.lm_cache) == lcp:
                        cached_tokens = lcp
                    else:
                        loaded.lm_cache = make_prompt_cache(loaded.model)
                        loaded.lm_cached_tokens = []
                else:
                    loaded.lm_cache = make_prompt_cache(loaded.model)
                    loaded.lm_cached_tokens = []
            else:
                loaded.lm_cache = make_prompt_cache(loaded.model)
                loaded.lm_cached_tokens = []

            suffix_ids = token_ids[cached_tokens:]
            pieces: List[str] = []
            gen_ids: List[int] = []
            for resp in stream_generate(
                loaded.model,
                loaded.tok,
                prompt=suffix_ids,
                prompt_cache=loaded.lm_cache,
                **kwargs,
            ):
                pieces.append(getattr(resp, "text", ""))
                tok_id = getattr(resp, "token", None)
                if isinstance(tok_id, int):
                    gen_ids.append(tok_id)

            new_offset = _cache_offset(loaded.lm_cache)
            full_seq = token_ids + gen_ids
            if new_offset is not None and 0 < new_offset <= len(full_seq):
                loaded.lm_cached_tokens = full_seq[:new_offset]
            else:
                loaded.lm_cache = None
                loaded.lm_cached_tokens = []
            return _GenOutput(
                text="".join(pieces).strip(),
                prompt_tokens=len(token_ids),
                completion_tokens=len(gen_ids),
                cached_tokens=cached_tokens,
            )
        except Exception:
            loaded.lm_cache = None
            loaded.lm_cached_tokens = []

    text = str(generate(loaded.model, loaded.tok, prompt=prompt, verbose=False, **kwargs)).strip()
    return _GenOutput(text=text)


def _generate_vlm(loaded: _LoadedModel, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> _GenOutput:
    from mlx_vlm import generate

    prompt = _format_vlm_prompt(loaded.tok, loaded.model.config, messages)
    gen_kwargs: Dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temp,
        "verbose": False,
    }
    use_cache = _prompt_cache_enabled() and loaded.vlm_cache_state is not None
    if use_cache:
        gen_kwargs["prompt_cache_state"] = loaded.vlm_cache_state
    try:
        out = generate(loaded.model, loaded.tok, prompt, **gen_kwargs)
    except Exception:
        if not use_cache:
            raise
        # Reset cache state and retry once cold so a stale/untrimmable cache
        # never breaks a request.
        loaded.vlm_cache_state = _new_vlm_cache_state()
        gen_kwargs.pop("prompt_cache_state", None)
        if loaded.vlm_cache_state is not None:
            gen_kwargs["prompt_cache_state"] = loaded.vlm_cache_state
        out = generate(loaded.model, loaded.tok, prompt, **gen_kwargs)

    text = str(getattr(out, "text", out)).strip()
    return _GenOutput(
        text=text,
        prompt_tokens=int(getattr(out, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(out, "generation_tokens", 0) or 0),
        cached_tokens=int(getattr(out, "cached_tokens", 0) or 0),
    )


def _generate_loaded_detail(loaded: Any, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> _GenOutput:
    holder = _as_loaded(loaded)
    if holder.kind == "lm":
        return _generate_lm(holder, messages, max_tokens, temp)
    return _generate_vlm(holder, messages, max_tokens, temp)


def _generate_loaded(loaded: Any, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    return _generate_loaded_detail(loaded, messages, max_tokens, temp).text


def _generate_mlx_lm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    return _generate_loaded(_load_model(model_path), messages, max_tokens, temp)


def _generate_mlx_vlm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    return _generate_loaded(_load_model(model_path), messages, max_tokens, temp)


def _respond(loaded: Any, req: Dict[str, Any], default_max_tokens: int) -> Dict[str, Any]:
    if req.get("operation") != "chat":
        return {"error": f"unsupported operation: {req.get('operation')}"}
    max_tokens = int(req.get("max_tokens") or default_max_tokens)
    temp = float(req["temperature"]) if req.get("temperature") is not None else 0.2
    messages = _inject_tools(req.get("messages") or [], req.get("tools"))
    gen = _generate_loaded_detail(loaded, messages, max_tokens, temp)
    raw_output = gen.text
    cleaned = re.sub(r"(?:<think>.*?</think>|<\|channel>thought.*?<channel\|>)", "", raw_output, flags=re.DOTALL).strip()
    content = cleaned or raw_output.strip()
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
    if gen.cached_tokens > 0:
        resp["cached_tokens"] = gen.cached_tokens
    if tool_calls:
        resp["tool_calls"] = tool_calls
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

        try:
            with contextlib.redirect_stdout(sys.stderr):
                loaded = _load_model(args.model)
        except Exception as exc:
            print(f"mlx load failed for {args.model}: {exc}", file=sys.stderr)
            return 1
        sys.stdout.write(json.dumps({"ready": True}) + "\n")
        sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = _respond(loaded, req, args.max_tokens)
            except Exception as exc:
                resp = {"error": f"mlx generation failed: {exc}"}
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
        loaded = _load_model(args.model)
        resp = _respond(loaded, req, args.max_tokens)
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
