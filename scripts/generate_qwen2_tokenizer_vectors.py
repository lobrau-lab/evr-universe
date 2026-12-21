#!/usr/bin/env python3
"""Reference tokenizer oracle for Phase 3B-A (evr-qwen / Qwen2ForCausalLM).

Uses the exact Hugging Face `transformers` + `tokenizers` stack from the
existing Python MLX path (Nova-Claw venv) ONLY as an offline test oracle to
generate versioned golden vectors. Python is never used in the native Go
tokenizer runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import unicodedata
from typing import Any, Dict, List

import tokenizers
import transformers
from transformers import AutoTokenizer


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def combined_tokenizer_hash(model_dir: str) -> str:
    """Matches server/mlx_scanner.go InspectMLXTokenizer deterministic hash."""
    candidates = [
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "chat_template.jinja",
    ]
    h = hashlib.sha256()
    for name in candidates:
        p = os.path.join(model_dir, name)
        if not os.path.isfile(p) or os.path.islink(p):
            continue
        with open(p, "rb") as fh:
            data = fh.read()
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(data)
        h.update(b"\x00")
    return "sha256:" + h.hexdigest()


def build_text_cases() -> List[Dict[str, str]]:
    long_block = "\n".join(
        [
            f"// Chunk {i}: EVR native MLX tokenizer verification (don't, I'll, WE'RE, 1234567890)."
            f"   trailing_spaces   \t\r\n"
            f"func compute_{i}(x float64) float64 {{ return x*x + {i}.5 }}"
            for i in range(40)
        ]
    )
    return [
        {
            "id": "plain_english_basic",
            "category": "plain_english",
            "input": "The quick brown fox jumps over the lazy dog.",
        },
        {
            "id": "plain_english_contractions",
            "category": "plain_english",
            "input": "I'm sure he's going, they're ready, we've tried, you'll see, it'd work, DON'T stop, WE'RE here, SHE'LL go.",
        },
        {
            "id": "punctuation_dense",
            "category": "punctuation",
            "input": "Hello, world! Wait... really?! (a+b)*c = [1, 2, 3]; {k: 'v'} -- @#$%^&*_+=|~`\"'\\/",
        },
        {
            "id": "unicode_multilingual",
            "category": "unicode",
            "input": "日本語のテスト、中文测试、한국어 테스트、Привет мир、مرحبا بالعالم、Γειά σου κόσμε、∑∫√∞≠≤≥",
        },
        {
            "id": "accented_nfc_precomposed",
            "category": "accented_text",
            "input": "café naïve résumé über façade jalapeño Ångström Łódź",
        },
        {
            "id": "accented_nfd_decomposed",
            "category": "accented_text",
            "input": "cafe\u0301 nai\u0308ve re\u0301sume\u0301 u\u0308ber fac\u0327ade A\u030angstro\u0308m",
        },
        {
            "id": "emoji_sequences",
            "category": "emoji",
            "input": "Rocket 🚀 fire 🔥 thumbs 👍🏽 family 👨‍👩‍👧‍👦 flag 🇺🇸 spark ✨",
        },
        {
            "id": "markdown_document",
            "category": "markdown",
            "input": "# Title\n\n- **Bold** item\n- `inline_code()`\n\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n",
        },
        {
            "id": "json_payload",
            "category": "json",
            "input": '{"model":"mlx/evr-qwen","temperature":0.0,"stream":true,"nested":{"arr":[1,2,3],"escaped":"line1\\nline2\\t\\"ok\\""}}',
        },
        {
            "id": "rust_code",
            "category": "rust_code",
            "input": "pub fn dot(a: &[f32], b: &[f32]) -> Result<f32, &'static str> {\n    if a.len() != b.len() { return Err(\"mismatch\"); }\n    Ok(a.iter().zip(b).map(|(x, y)| x * y).sum())\n}\n",
        },
        {
            "id": "go_code",
            "category": "go_code",
            "input": "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tfor i := 0; i < 3; i++ {\n\t\tfmt.Printf(\"step=%d\\n\", i)\n\t}\n}\n",
        },
        {
            "id": "shell_commands",
            "category": "shell_commands",
            "input": "env -i PATH=/usr/bin:/bin ./dist/EVR.app/Contents/MacOS/evrd --self-check --model-root \"$HOME/projects/models\" | jq '.ggml_backends[]'",
        },
        {
            "id": "tool_call_json",
            "category": "tool_call_json",
            "input": "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"server/mlx_scanner.go\", \"start_line\": 1, \"end_line\": 40}}\n</tool_call>",
        },
        {
            "id": "empty_input",
            "category": "empty_input",
            "input": "",
        },
        {
            "id": "whitespace_lookahead_edges",
            "category": "whitespace_edges",
            "input": "   leading   four    spaces\n\n\t\ttabs   \r\nCRLF\r\n  trailing   ",
        },
        {
            "id": "special_tokens_mixed",
            "category": "special_tokens",
            "input": "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<|endoftext|>",
        },
        {
            "id": "special_tokens_fim_and_tools",
            "category": "special_tokens",
            "input": "<|fim_prefix|>func add(a, b int) int {\n<|fim_suffix|>\n}<|fim_middle|>    return a + b<|file_sep|><tool_call>{}</tool_call>",
        },
        {
            "id": "long_input",
            "category": "long_input",
            "input": long_block,
        },
    ]


def build_chat_cases() -> List[Dict[str, Any]]:
    return [
        {
            "id": "chat_user_only_default_system",
            "add_generation_prompt": True,
            "messages": [
                {"role": "user", "content": "Write a Go function that reverses a string."},
            ],
            "tools": None,
        },
        {
            "id": "chat_system_user_assistant_multi_turn",
            "add_generation_prompt": True,
            "messages": [
                {"role": "system", "content": "You are a terse systems engineer."},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
                {"role": "user", "content": "Multiply that by 10."},
            ],
            "tools": None,
        },
        {
            "id": "chat_no_generation_prompt",
            "add_generation_prompt": False,
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Ping"},
                {"role": "assistant", "content": "Pong"},
            ],
            "tools": None,
        },
        {
            "id": "chat_with_tools_and_tool_response",
            "add_generation_prompt": True,
            "messages": [
                {"role": "system", "content": "Use tools when needed."},
                {"role": "user", "content": "Read go.mod"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "go.mod"},
                            }
                        }
                    ],
                },
                {"role": "tool", "content": "module evr-universe\n\ngo 1.22\n"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/Users/tk/projects/models/evr-qwen")
    parser.add_argument(
        "--out",
        default="server/testdata/qwen2_tokenizer_golden_v1.json",
    )
    args = parser.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)

    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as fh:
        model_cfg = json.load(fh)

    text_vectors = []
    for case in build_text_cases():
        inp = case["input"]
        enc = tok(inp, add_special_tokens=False)
        ids = list(enc["input_ids"])
        mask = list(enc["attention_mask"])
        dec_keep = tok.decode(ids, skip_special_tokens=False)
        dec_skip = tok.decode(ids, skip_special_tokens=True)
        norm_nfc = unicodedata.normalize("NFC", inp)
        text_vectors.append(
            {
                "id": case["id"],
                "category": case["category"],
                "input": inp,
                "normalized_nfc": norm_nfc,
                "token_ids": ids,
                "attention_mask": mask,
                "decoded_keep_special": dec_keep,
                "decoded_skip_special": dec_skip,
                "round_trip_matches_nfc": dec_keep == norm_nfc,
            }
        )

    chat_vectors = []
    for ccase in build_chat_cases():
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": ccase["add_generation_prompt"],
        }
        if ccase["tools"] is not None:
            kwargs["tools"] = ccase["tools"]
        rendered = tok.apply_chat_template(ccase["messages"], **kwargs)
        enc = tok(rendered, add_special_tokens=False)
        chat_vectors.append(
            {
                "id": ccase["id"],
                "add_generation_prompt": ccase["add_generation_prompt"],
                "messages": ccase["messages"],
                "tools": ccase["tools"],
                "rendered": rendered,
                "token_ids": list(enc["input_ids"]),
                "attention_mask": list(enc["attention_mask"]),
            }
        )

    out_doc = {
        "reference_vectors_version": "qwen2-golden-v1",
        "model_id": "mlx/evr-qwen",
        "architecture": (model_cfg.get("architectures") or [""])[0],
        "vocab_size": int(model_cfg.get("vocab_size", 0)),
        "tokenizer_vocab_len": len(tok),
        "tokenizer_json_sha256": sha256_file(os.path.join(model_dir, "tokenizer.json")),
        "tokenizer_config_sha256": sha256_file(os.path.join(model_dir, "tokenizer_config.json")),
        "chat_template_sha256": sha256_file(os.path.join(model_dir, "chat_template.jinja")),
        "combined_tokenizer_hash": combined_tokenizer_hash(model_dir),
        "oracle": {
            "transformers_version": transformers.__version__,
            "tokenizers_version": tokenizers.__version__,
        },
        "special_tokens": {
            "eos_token": tok.eos_token,
            "eos_token_id": tok.eos_token_id,
            "pad_token": tok.pad_token,
            "pad_token_id": tok.pad_token_id,
            "bos_token": tok.bos_token,
            "bos_token_id": tok.bos_token_id,
            "im_start_id": tok.convert_tokens_to_ids("<|im_start|>"),
            "im_end_id": tok.convert_tokens_to_ids("<|im_end|>"),
            "endoftext_id": tok.convert_tokens_to_ids("<|endoftext|>"),
        },
        "text_vectors": text_vectors,
        "chat_vectors": chat_vectors,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out_doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(
        f"Wrote {len(text_vectors)} text vectors + {len(chat_vectors)} chat vectors "
        f"to {args.out} (combined_hash={out_doc['combined_tokenizer_hash'][:24]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
