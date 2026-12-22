#!/usr/bin/env python3
"""Generate offline multi-step greedy token parity vectors for evr-qwen.

Runs mlx_lm (Python reference oracle) with temperature=0 on 4 prompt categories:
  1. Plain English
  2. Code
  3. Unicode / emoji
  4. Longer multi-step KV-cache decode prompt

Output: server/testdata/qwen2_generation_parity_v1.json
"""
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL_DIR = os.environ.get("EVR_TEST_QWEN2_DIR", "/Users/tk/projects/models/evr-qwen")
OUT_PATH = Path(__file__).resolve().parent.parent / "server" / "testdata" / "qwen2_generation_parity_v1.json"

CASES = [
    {
        "id": "plain_english",
        "category": "plain_english",
        "prompt": "<|im_start|>user\nReply with one short sentence explaining what gravity is.<|im_end|>\n<|im_start|>assistant\n",
        "max_tokens": 12,
    },
    {
        "id": "python_code",
        "category": "code",
        "prompt": "<|im_start|>user\nWrite a Python function add(a, b) that returns a + b.<|im_end|>\n<|im_start|>assistant\n",
        "max_tokens": 16,
    },
    {
        "id": "unicode_emoji",
        "category": "unicode_emoji",
        "prompt": "<|im_start|>user\nRepeat this exact phrase with the emoji: Café 🚀 ready!<|im_end|>\n<|im_start|>assistant\n",
        "max_tokens": 14,
    },
    {
        "id": "multi_step_kv",
        "category": "multi_step_kv_cache",
        "prompt": (
            "<|im_start|>system\nYou are a concise technical assistant.<|im_end|>\n"
            "<|im_start|>user\nList the first five prime numbers separated by commas, "
            "followed by a brief one-sentence definition of a prime number.<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        "max_tokens": 24,
    },
]

STOP_TOKEN_IDS = {151645, 151643}  # <|im_end|>, <|endoftext|>


def greedy_generate(model, tokenizer, prompt: str, max_tokens: int):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    cache = make_prompt_cache(model)

    x = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(x, cache=cache)
    mx.eval(logits)

    generated_ids = []
    finish_reason = "length"
    for step in range(max_tokens):
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        generated_ids.append(next_tok)
        if next_tok in STOP_TOKEN_IDS:
            finish_reason = "stop"
            break
        if step == max_tokens - 1:
            finish_reason = "length"
            break
        x_next = mx.array([[next_tok]], dtype=mx.int32)
        logits = model(x_next, cache=cache)
        mx.eval(logits)

    non_stop_ids = [t for t in generated_ids if t not in STOP_TOKEN_IDS]
    decoded_text = tokenizer.decode(non_stop_ids, skip_special_tokens=True)
    return {
        "prompt_token_ids": prompt_ids,
        "generated_token_ids": generated_ids,
        "decoded_text": decoded_text,
        "finish_reason": finish_reason,
    }


def main():
    model, tokenizer = load(MODEL_DIR)
    results = []
    for case in CASES:
        out = greedy_generate(model, tokenizer, case["prompt"], case["max_tokens"])
        results.append({
            "id": case["id"],
            "category": case["category"],
            "prompt": case["prompt"],
            "max_tokens": case["max_tokens"],
            **out,
        })
        print(f"[{case['id']}] prompt={len(out['prompt_token_ids'])} gen={len(out['generated_token_ids'])} finish={out['finish_reason']} text={out['decoded_text']!r}")

    payload = {
        "schema_version": "qwen2-generation-parity-v1",
        "model_id": "mlx/evr-qwen",
        "model_dir": MODEL_DIR,
        "oracle_backend": "mlx_lm_python",
        "temperature": 0.0,
        "stop_token_ids": sorted(STOP_TOKEN_IDS),
        "cases": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} parity cases -> {OUT_PATH}")


if __name__ == "__main__":
    main()
