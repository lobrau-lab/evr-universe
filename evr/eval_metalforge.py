#!/usr/bin/env python3
"""Blind, execution-verified Phase 1 benchmark harness for MetalForge vs. evr-qwen.

Measures:
  1. 5-language compiler/test-verified pass@1 (Python, Go, C++, Swift, Bash)
  2. Strict JSON tool-calling (syntax validity + semantic accuracy + abstention)
  3. Exact wall-clock latency & tok/s (plus 2048-in / 512-out equal-wall-clock probe)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CODE_TASKS: List[Dict[str, Any]] = [
    {
        "id": "py_rle_codec",
        "lang": "python",
        "prompt": (
            "Write a Python 3 function `rle_encode(s: str) -> str` and `rle_decode(s: str) -> str` "
            "using `<count>:<char>;` format for non-empty strings (empty string maps to empty string). "
            "Must handle digits and colons in the input safely by using `<count>:<single_char>;` parsing. "
            "Output ONLY valid Python code inside a ```python``` block."
        ),
        "test": """
assert rle_encode("") == ""
assert rle_decode("") == ""
for sample in ["aaabbc", "111:::;;;", "a", "xyzxyz", "   !!"]:
    enc = rle_encode(sample)
    assert rle_decode(enc) == sample, f"roundtrip failed for {sample!r}: {enc!r}"
assert rle_encode("aaab") == "3:a;1:b;"
print("PASS")
""",
    },
    {
        "id": "py_interval_merge",
        "lang": "python",
        "prompt": (
            "Write a Python 3 function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges overlapping or adjacent closed integer intervals `[a, b]` (so `(1,3)` and `(4,5)` merge to `(1,5)`) "
            "and returns sorted tuples. Output ONLY valid Python code inside a ```python``` block."
        ),
        "test": """
assert merge_intervals([]) == []
assert merge_intervals([(5, 7), (1, 3), (4, 5)]) == [(1, 7)]
assert merge_intervals([(1, 2), (5, 6), (2, 4)]) == [(1, 6)]
assert merge_intervals([(10, 12), (1, 2)]) == [(1, 2), (10, 12)]
print("PASS")
""",
    },
    {
        "id": "go_ring_buffer",
        "lang": "go",
        "prompt": (
            "Write a Go package `main` implementing a fixed-capacity integer ring buffer `type Ring struct` with "
            "`NewRing(cap int) *Ring`, `Push(v int) bool` (returns false if full), `Pop() (int, bool)`, and `Len() int`. "
            "Do NOT include `func main()`. Output ONLY valid Go code inside a ```go``` block."
        ),
        "test": """
package main
import "testing"
func TestRing(t *testing.T) {
    r := NewRing(2)
    if !r.Push(10) || !r.Push(20) || r.Push(30) { t.Fatal("push mismatch") }
    if r.Len() != 2 { t.Fatalf("len=%d", r.Len()) }
    v, ok := r.Pop()
    if !ok || v != 10 { t.Fatalf("pop1=%d,%v", v, ok) }
    if !r.Push(30) { t.Fatal("wrap push failed") }
    v2, ok2 := r.Pop()
    v3, ok3 := r.Pop()
    if !ok2 || v2 != 20 || !ok3 || v3 != 30 { t.Fatalf("pop23=%d,%d", v2, v3) }
    if _, ok4 := r.Pop(); ok4 { t.Fatal("expected empty") }
}
""",
    },
    {
        "id": "go_parse_kv",
        "lang": "go",
        "prompt": (
            "Write a Go package `main` with `func ParseKV(input string) map[string]string` that parses newline-separated "
            "`key=value` lines, ignoring blank lines and `#` comments, trimming whitespace around keys and values, "
            "and splitting only on the first `=`. Do NOT include `func main()`. Output ONLY valid Go code inside a ```go``` block."
        ),
        "test": """
package main
import "testing"
func TestParseKV(t *testing.T) {
    m := ParseKV("# comment\\n host = 127.0.0.1 \\n\\nurl=http://a?x=1\\n")
    if m["host"] != "127.0.0.1" || m["url"] != "http://a?x=1" || len(m) != 2 {
        t.Fatalf("unexpected map: %#v", m)
    }
}
""",
    },
    {
        "id": "cpp_lru_cache",
        "lang": "cpp",
        "prompt": (
            "Write C++20 code defining `class LRUCache` with constructor `LRUCache(int cap)`, "
            "`int get(int key)` (returns -1 if missing), and `void put(int key, int val)` in O(1) average time. "
            "Include all needed headers, do NOT include `main()`. Output ONLY valid C++ code inside a ```cpp``` block."
        ),
        "test": """
#include <cassert>
#include <iostream>
int main() {
    LRUCache c(2);
    c.put(1, 10);
    c.put(2, 20);
    assert(c.get(1) == 10);
    c.put(3, 30);
    assert(c.get(2) == -1);
    assert(c.get(3) == 30);
    c.put(1, 100);
    assert(c.get(1) == 100);
    std::cout << "PASS\\n";
    return 0;
}
""",
    },
    {
        "id": "cpp_utf8_len",
        "lang": "cpp",
        "prompt": (
            "Write a C++20 function `size_t utf8_codepoint_count(const std::string& s)` that counts the number of UTF-8 "
            "code points in a valid UTF-8 string (count bytes where `(byte & 0xC0) != 0x80`). "
            "Include needed headers, do NOT include `main()`. Output ONLY valid C++ code inside a ```cpp``` block."
        ),
        "test": """
#include <cassert>
#include <iostream>
int main() {
    assert(utf8_codepoint_count("") == 0);
    assert(utf8_codepoint_count("hello") == 5);
    assert(utf8_codepoint_count("caf\\xC3\\xA9") == 4);
    assert(utf8_codepoint_count("\\xF0\\x9F\\x9A\\x80ok") == 3);
    std::cout << "PASS\\n";
    return 0;
}
""",
    },
    {
        "id": "swift_balanced_brackets",
        "lang": "swift",
        "prompt": (
            "Write a Swift function `func isBalanced(_ s: String) -> Bool` that returns true iff all `()`, `[]`, and `{}` "
            "brackets in `s` are properly balanced and nested (ignore non-bracket characters). "
            "Output ONLY valid Swift code inside a ```swift``` block."
        ),
        "test": """
assert(isBalanced("a(b[c{d}e]f)g") == true)
assert(isBalanced("([)]") == false)
assert(isBalanced("{[()]}") == true)
assert(isBalanced("(") == false)
assert(isBalanced("") == true)
print("PASS")
""",
    },
    {
        "id": "swift_top_k_words",
        "lang": "swift",
        "prompt": (
            "Write a Swift function `func topKWords(_ words: [String], _ k: Int) -> [String]` returning the `k` most "
            "frequent words sorted by descending frequency and ascending lexicographical order for ties. "
            "Output ONLY valid Swift code inside a ```swift``` block."
        ),
        "test": """
assert(topKWords(["go", "swift", "go", "rust", "swift", "c"], 2) == ["go", "swift"])
assert(topKWords(["b", "a", "c"], 2) == ["a", "b"])
assert(topKWords([], 3) == [])
print("PASS")
""",
    },
    {
        "id": "bash_count_ext",
        "lang": "bash",
        "prompt": (
            "Write a Bash function `count_ext() { ... }` that takes a directory `$1` and extension `$2` (without leading dot, "
            "e.g. `py`), and prints the integer count of regular files directly or recursively inside `$1` whose filename ends "
            "with `.$2`. Output ONLY valid Bash code inside a ```bash``` block."
        ),
        "test": """
set -euo pipefail
d="$(mktemp -d)"
trap 'rm -rf "$d"' EXIT
mkdir -p "$d/sub"
touch "$d/a.py" "$d/sub/b.py" "$d/c.txt" "$d/py"
out="$(count_ext "$d" py | tr -d '[:space:]')"
[[ "$out" == "2" ]] && echo "PASS"
""",
    },
    {
        "id": "bash_safe_csv_col",
        "lang": "bash",
        "prompt": (
            "Write a Bash function `sum_csv_col() { ... }` that takes a CSV file path `$1` (with a header row) and a 1-based "
            "integer column index `$2`, and prints the integer sum of that column across all data rows (excluding the header). "
            "Output ONLY valid Bash code inside a ```bash``` block."
        ),
        "test": """
set -euo pipefail
f="$(mktemp)"
trap 'rm -f "$f"' EXIT
printf 'name,val,extra\\na,10,1\\nb,25,2\\nc,5,3\\n' > "$f"
out="$(sum_csv_col "$f" 2 | tr -d '[:space:]')"
[[ "$out" == "40" ]] && echo "PASS"
""",
    },
]

TOOL_CASES: List[Dict[str, Any]] = [
    {
        "id": "tool_read_single",
        "prompt": "Read the file `/etc/hosts` to check localhost mappings.",
        "expected_name": "read_file",
        "required_keys": {"path": str},
    },
    {
        "id": "tool_write_nested",
        "prompt": "Write the text `port = 8080` to `config.toml` with overwrite enabled.",
        "expected_name": "write_file",
        "required_keys": {"path": str, "content": str},
    },
    {
        "id": "tool_search_query",
        "prompt": "Look up the latest stable Go release version online.",
        "expected_name": "search_online",
        "required_keys": {"query": str},
    },
    {
        "id": "tool_run_tests",
        "prompt": "Run the test suite in `evr/test_train.py` with verbose mode on.",
        "expected_name": "run_tests",
        "required_keys": {"target": str, "verbose": bool},
    },
    {
        "id": "tool_abstain_missing",
        "prompt": "Delete the broken file from my project.",
        "expected_name": None,
        "required_keys": {},
    },
]

TOOL_SYSTEM_PROMPT = (
    "You are a precise systems assistant. Available tools:\n"
    '- read_file: {"path": string}\n'
    '- write_file: {"path": string, "content": string, "overwrite": boolean}\n'
    '- search_online: {"query": string}\n'
    '- run_tests: {"target": string, "verbose": boolean}\n'
    'If a tool call is appropriate and all required inputs are known, respond ONLY with strict JSON: '
    '{"name": "<tool>", "arguments": {...}}. '
    'If required inputs are missing or ambiguous, respond ONLY with strict JSON: {"name": null, "clarification": "<question>"}.'
)


def extract_code(text: str, lang: str) -> str:
    m = re.search(rf"```(?:{re.escape(lang)}|[a-zA-Z0-9_+-]*)\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    return text.strip()


def verify_code(lang: str, code: str, test_harness: str) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        try:
            if lang == "python":
                p = root / "sol.py"
                p.write_text(code + "\n\n" + test_harness + "\n", encoding="utf-8")
                res = subprocess.run(["python3", str(p)], capture_output=True, text=True, timeout=10)
                ok = res.returncode == 0 and "PASS" in res.stdout
                return ok, (res.stdout + res.stderr).strip()[:240]
            if lang == "go":
                (root / "go.mod").write_text("module evaltmp\n\ngo 1.22\n", encoding="utf-8")
                (root / "sol.go").write_text(code + "\n", encoding="utf-8")
                (root / "sol_test.go").write_text(test_harness.strip() + "\n", encoding="utf-8")
                res = subprocess.run(["go", "test", "."], cwd=root, capture_output=True, text=True, timeout=20)
                ok = res.returncode == 0
                return ok, (res.stdout + res.stderr).strip()[:240]
            if lang == "cpp":
                p = root / "sol.cpp"
                exe = root / "sol"
                p.write_text(code + "\n\n" + test_harness + "\n", encoding="utf-8")
                comp = subprocess.run(
                    ["clang++", "-std=c++20", "-O2", str(p), "-o", str(exe)],
                    capture_output=True, text=True, timeout=20,
                )
                if comp.returncode != 0:
                    return False, f"compile_err: {comp.stderr.strip()[:220]}"
                res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
                ok = res.returncode == 0 and "PASS" in res.stdout
                return ok, (res.stdout + res.stderr).strip()[:240]
            if lang == "swift":
                p = root / "sol.swift"
                exe = root / "sol"
                p.write_text(code + "\n\n" + test_harness + "\n", encoding="utf-8")
                swift_bin = "/usr/bin/swiftc" if Path("/usr/bin/swiftc").exists() else "swiftc"
                comp = subprocess.run([swift_bin, str(p), "-o", str(exe)], capture_output=True, text=True, timeout=30)
                if comp.returncode != 0:
                    return False, f"compile_err: {comp.stderr.strip()[:220]}"
                res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
                ok = res.returncode == 0 and "PASS" in res.stdout
                return ok, (res.stdout + res.stderr).strip()[:240]
            if lang == "bash":
                p = root / "sol.sh"
                p.write_text("#!/usr/bin/env bash\n" + code + "\n\n" + test_harness + "\n", encoding="utf-8")
                res = subprocess.run(["bash", str(p)], capture_output=True, text=True, timeout=10)
                ok = res.returncode == 0 and "PASS" in res.stdout
                return ok, (res.stdout + res.stderr).strip()[:240]
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"harness_error:{exc}"
    return False, f"unsupported_lang:{lang}"


def score_tool_output(raw: str, expected_name: Optional[str], required_keys: Dict[str, type]) -> Tuple[bool, bool, str]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        obj = json.loads(txt)
    except Exception as exc:
        return False, False, f"json_parse_error:{exc}"
    if not isinstance(obj, dict):
        return False, False, "not_json_object"
    name = obj.get("name")
    if expected_name is None:
        if name is None and isinstance(obj.get("clarification"), str) and obj["clarification"].strip():
            return True, True, "abstain_ok"
        return False, True, f"expected_abstain_got:{name!r}"
    if name != expected_name:
        return False, True, f"wrong_tool:{name!r}!= {expected_name!r}"
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return False, False, "missing_arguments_dict"
    for k, typ in required_keys.items():
        if k not in args or not isinstance(args[k], typ):
            return False, False, f"bad_arg:{k}"
    return True, True, "ok"


def run_mlx_eval(model_path: str, max_tokens: int = 512, run_latency_probe: bool = True) -> Dict[str, Any]:
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    t_load = time.perf_counter()
    model, tokenizer = mlx_lm.load(model_path)
    load_s = round(time.perf_counter() - t_load, 2)
    sampler = make_sampler(temp=0.0)

    def gen(system_prompt: str, user_prompt: str, max_tok: int = max_tokens) -> Tuple[str, float, int]:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        t0 = time.perf_counter()
        out = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=max_tok, sampler=sampler, verbose=False)
        dt = time.perf_counter() - t0
        out_toks = len(tokenizer.encode(out))
        return out, dt, out_toks

    code_results = []
    by_lang: Dict[str, Dict[str, int]] = {}
    for task in CODE_TASKS:
        out, dt, n_tok = gen("You are an expert systems programmer. Return clean, minimal, compiling code only.", task["prompt"])
        code = extract_code(out, task["lang"])
        ok, detail = verify_code(task["lang"], code, task["test"])
        by_lang.setdefault(task["lang"], {"passed": 0, "total": 0})
        by_lang[task["lang"]]["total"] += 1
        if ok:
            by_lang[task["lang"]]["passed"] += 1
        code_results.append({
            "id": task["id"],
            "lang": task["lang"],
            "pass": ok,
            "latency_s": round(dt, 2),
            "tokens": n_tok,
            "tok_per_s": round(n_tok / max(dt, 1e-6), 1),
            "detail": detail,
        })

    tool_results = []
    tool_syntax_ok = 0
    tool_sem_ok = 0
    for tc in TOOL_CASES:
        out, dt, n_tok = gen(TOOL_SYSTEM_PROMPT, tc["prompt"], max_tok=160)
        sem_ok, syn_ok, reason = score_tool_output(out, tc["expected_name"], tc["required_keys"])
        if syn_ok:
            tool_syntax_ok += 1
        if sem_ok:
            tool_sem_ok += 1
        tool_results.append({
            "id": tc["id"],
            "semantic_pass": sem_ok,
            "syntax_ok": syn_ok,
            "reason": reason,
            "latency_s": round(dt, 2),
            "output": out[:200],
        })

    latency_probe = None
    if run_latency_probe:
        filler = "def helper_fn(x: int) -> int:\n    return (x * 31 + 7) & 0xFFFF\n\n"
        long_prompt = "Review the following context and implement a 512-token detailed design for a ring buffer.\n" + (filler * 95)
        prompt_ids = tokenizer.encode(long_prompt)[:2048]
        prompt_text = tokenizer.decode(prompt_ids)
        t0 = time.perf_counter()
        out = mlx_lm.generate(model, tokenizer, prompt=prompt_text, max_tokens=512, sampler=sampler, verbose=False)
        dt = time.perf_counter() - t0
        out_toks = len(tokenizer.encode(out))
        latency_probe = {
            "prompt_tokens": len(prompt_ids),
            "output_tokens": out_toks,
            "wall_clock_s": round(dt, 2),
            "effective_tok_per_s": round(out_toks / max(dt, 1e-6), 1),
        }

    code_passed = sum(1 for r in code_results if r["pass"])
    return {
        "model": model_path,
        "load_s": load_s,
        "code_pass_at_1": f"{code_passed}/{len(code_results)}",
        "code_pass_rate": round(code_passed / len(code_results), 4),
        "by_lang": by_lang,
        "tool_semantic_pass": f"{tool_sem_ok}/{len(tool_results)}",
        "tool_syntax_pass": f"{tool_syntax_ok}/{len(tool_results)}",
        "latency_probe_2048_in_512_out": latency_probe,
        "code_results": code_results,
        "tool_results": tool_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local MLX model path")
    parser.add_argument("--out", type=Path, default=None, help="Save JSON scoreboard to path")
    parser.add_argument("--skip-latency-probe", action="store_true")
    args = parser.parse_args()
    result = run_mlx_eval(args.model, run_latency_probe=not args.skip_latency_probe)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "model": result["model"],
        "load_s": result["load_s"],
        "code_pass_at_1": result["code_pass_at_1"],
        "by_lang": result["by_lang"],
        "tool_semantic_pass": result["tool_semantic_pass"],
        "tool_syntax_pass": result["tool_syntax_pass"],
        "latency_probe_2048_in_512_out": result["latency_probe_2048_in_512_out"],
    }, indent=2))


if __name__ == "__main__":
    main()
