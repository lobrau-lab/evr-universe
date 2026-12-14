#!/usr/bin/env python3
"""Command-provider adapter for local MLX / MLX-VLM models in evrd."""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from typing import Any, Dict, List, Optional


def _inject_tools(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    formatted = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        item = dict(m)
        if item.get("content") is None:
            item["content"] = ""
        if item.get("tool_calls") and not item["content"]:
            item["content"] = json.dumps({"tool_calls": item["tool_calls"]})
        formatted.append(item)
    if not tools:
        return formatted
    tool_instruction = (
        "\n\nAvailable tools (use strictly when needed):\n"
        f"{json.dumps(tools, separators=(',', ':'), ensure_ascii=False)}\n"
        'To call a tool, respond with ONLY a JSON object: {"tool":"<name>","arguments":{<args>}}\n'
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


def _load_model(model_path: str):
    """Load an MLX model once; returns (kind, model, tokenizer_or_processor)."""
    try:
        from mlx_lm import load

        model, tokenizer = load(model_path)
        return ("lm", model, tokenizer)
    except Exception:
        from mlx_vlm import load

        model, processor = load(model_path)
        return ("vlm", model, processor)


def _generate_loaded(loaded, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    kind, model, tok = loaded
    if kind == "lm":
        from mlx_lm import generate

        prompt = _format_prompt(tok, messages)
        kwargs: Dict[str, Any] = {"prompt": prompt, "max_tokens": max_tokens, "verbose": False}
        try:
            from mlx_lm.sample_utils import make_sampler
            kwargs["sampler"] = make_sampler(temp=temp)
        except Exception:
            pass
        return str(generate(model, tok, **kwargs)).strip()
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    prompt = apply_chat_template(tok, model.config, messages, num_images=0)
    out = generate(model, tok, prompt, max_tokens=max_tokens, temperature=temp, verbose=False)
    return str(getattr(out, "text", out)).strip()


def _generate_mlx_lm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    return _generate_loaded(_load_model(model_path), messages, max_tokens, temp)


def _generate_mlx_vlm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    return _generate_loaded(_load_model(model_path), messages, max_tokens, temp)


def _respond(loaded, req: Dict[str, Any], default_max_tokens: int) -> Dict[str, Any]:
    if req.get("operation") != "chat":
        return {"error": f"unsupported operation: {req.get('operation')}"}
    max_tokens = int(req.get("max_tokens") or default_max_tokens)
    temp = float(req["temperature"]) if req.get("temperature") is not None else 0.2
    messages = _inject_tools(req.get("messages") or [], req.get("tools"))
    raw_output = _generate_loaded(loaded, messages, max_tokens, temp)
    cleaned = re.sub(r"(?:<think>.*?</think>|<\|channel>thought.*?<channel\|>)", "", raw_output, flags=re.DOTALL).strip()
    content = cleaned or raw_output.strip()
    tool_calls = _extract_tool_calls(content)
    prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
    resp: Dict[str, Any] = {
        "content": "" if tool_calls else content,
        "prompt_tokens": max(1, (prompt_chars + 3) // 4),
        "completion_tokens": max(1, (len(raw_output) + 3) // 4) if raw_output else 0,
    }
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
