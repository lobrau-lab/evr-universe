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
        f"```json\n{json.dumps(tools, indent=2)}\n```\n"
        'To call a tool, respond with ONLY a JSON object in this format:\n'
        '{"tool": "<name>", "arguments": {<args>}}\n'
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
                messages, tokenize=False, add_generation_prompt=True
            )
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
                        "function": {"name": name, "arguments": args},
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
            "function": {"name": name, "arguments": arguments},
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
                    "function": {"name": name, "arguments": parsed},
                })
        except Exception:
            pass
    return tool_calls


def _generate_mlx_lm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    from mlx_lm import generate, load

    model, tokenizer = load(model_path)
    prompt = _format_prompt(tokenizer, messages)
    kwargs: Dict[str, Any] = {"prompt": prompt, "max_tokens": max_tokens, "verbose": False}
    try:
        from mlx_lm.sample_utils import make_sampler
        kwargs["sampler"] = make_sampler(temp=temp)
    except Exception:
        pass
    return str(generate(model, tokenizer, **kwargs)).strip()


def _generate_mlx_vlm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int, temp: float) -> str:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(model_path)
    prompt = apply_chat_template(processor, model.config, messages, num_images=0)
    out = generate(model, processor, prompt, max_tokens=max_tokens, temperature=temp, verbose=False)
    return str(getattr(out, "text", out)).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local MLX model path or HF repo ID")
    parser.add_argument("--max-tokens", type=int, default=1536)
    args = parser.parse_args()

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1

    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1

    max_tokens = int(req.get("max_tokens") or args.max_tokens)
    temp = float(req["temperature"]) if req.get("temperature") is not None else 0.2
    messages = _inject_tools(req.get("messages") or [], req.get("tools"))

    try:
        raw_output = _generate_mlx_lm(args.model, messages, max_tokens, temp)
    except Exception:
        try:
            raw_output = _generate_mlx_vlm(args.model, messages, max_tokens, temp)
        except Exception as exc:
            print(f"mlx generation failed for {args.model}: {exc}", file=sys.stderr)
            return 1

    cleaned = re.sub(r"(?:<think>.*?</think>|<\|channel>thought.*?<channel\|>)", "", raw_output, flags=re.DOTALL).strip()
    content = cleaned or raw_output.strip()
    tool_calls = _extract_tool_calls(content)
    resp: Dict[str, Any] = {"content": "" if tool_calls else content}
    if tool_calls:
        resp["tool_calls"] = tool_calls
    print(json.dumps(resp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
