#!/usr/bin/env python3
"""Command-provider adapter for local MLX / MLX-VLM models in evrd."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List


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


def _generate_mlx_lm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int) -> str:
    from mlx_lm import generate, load

    model, tokenizer = load(model_path)
    prompt = _format_prompt(tokenizer, messages)
    return str(generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)).strip()


def _generate_mlx_vlm(model_path: str, messages: List[Dict[str, Any]], max_tokens: int) -> str:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(model_path)
    prompt = apply_chat_template(processor, model.config, messages, num_images=0)
    out = generate(model, processor, prompt, max_tokens=max_tokens, verbose=False)
    return str(getattr(out, "text", out)).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local MLX model path or HF repo ID")
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1

    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1

    messages = req.get("messages") or []
    try:
        content = _generate_mlx_lm(args.model, messages, args.max_tokens)
    except Exception:
        try:
            content = _generate_mlx_vlm(args.model, messages, args.max_tokens)
        except Exception as exc:
            print(f"mlx generation failed for {args.model}: {exc}", file=sys.stderr)
            return 1

    print(json.dumps({"content": content}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
