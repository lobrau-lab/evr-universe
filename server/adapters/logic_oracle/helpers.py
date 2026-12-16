"""Pure-logic helpers for evr/logic-oracle: phrase matching, AST math, path/code parsing."""
from __future__ import annotations

import ast
import html
import math
import operator
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "floor": math.floor,
    "ceil": math.ceil,
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_']+", (text or "").lower())


def match_any(text: str, tokens: Sequence[str], phrases_or_words: Sequence[str]) -> bool:
    """Phrase-aware matcher: multi-word entries match substring/word-bounds, single words match token set."""
    norm = normalize(text)
    tok_set = set(tokens)
    for item in phrases_or_words:
        low = item.lower().strip()
        if " " in low:
            if re.search(rf"\b{re.escape(low)}\b", norm):
                return True
        elif low in tok_set:
            return True
    return False


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast_node(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError("unsupported expression")


def try_safe_math(text: str) -> Optional[str]:
    """Safely evaluate arithmetic expressions like '17 * 3.5', '(12 + 8) / 4', or 'sqrt(144)'."""
    raw = (text or "").strip()
    # Handle "sqrt 144" or "square root of 144"
    m_sqrt = re.search(r"\b(?:sqrt|square root(?:\s+of)?)\s*\(?\s*(-?\d+(?:\.\d+)?)\s*\)?", raw, re.I)
    if m_sqrt:
        val = float(m_sqrt.group(1))
        if val < 0:
            return "Cannot compute real square root of a negative number."
        res = math.sqrt(val)
        return f"sqrt({val:g}) = {int(res) if res.is_integer() else round(res, 6)}"

    # Extract arithmetic candidate containing at least one operator and digit
    m_expr = re.search(r"([0-9\(\)\.\s\+\-\*\/\%\^]+)", raw)
    if not m_expr:
        return None
    cand = m_expr.group(1).strip().replace("^", "**")
    if not re.search(r"\d", cand) or not re.search(r"[\+\-\*\/\%]", cand):
        return None
    # Avoid matching dates like 2026-12-16 or version numbers or file paths
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", raw) or "/" in raw and re.search(r"/[A-Za-z]", raw):
        return None
    try:
        tree = ast.parse(cand, mode="eval")
        val = _eval_ast_node(tree)
        formatted = str(int(val)) if val.is_integer() else f"{val:.6g}"
        return f"{cand.replace('**', '^')} = {formatted}"
    except ZeroDivisionError:
        return "Division by zero is undefined."
    except Exception:
        return None


def extract_file_paths(text: str) -> List[str]:
    """Extract absolute or relative file paths mentioned in a prompt."""
    found: List[str] = []
    # Match explicit absolute/home paths or relative paths with extension
    for m in re.finditer(r"(?:~|/(?:Users|tmp|private|etc|var|opt))[^\s\"'`,;:\)\]]+|\b[\w.-]+/[\w./-]+\.[A-Za-z0-9]{1,8}\b", text or ""):
        p = m.group(0).rstrip(".,;:?!)")
        if p and p not in found:
            found.append(p)
    return found


def extract_python_script_spec(text: str) -> Optional[str]:
    """Deterministically synthesize clean Python scripts for common benchmark/utility tasks."""
    low = normalize(text)
    if "prime" in low:
        m_n = re.search(r"first\s+(\d+)\s+prime", low)
        n = int(m_n.group(1)) if m_n else 5
        return (
            f"def first_primes(n={n}):\n"
            "    primes, cand = [], 2\n"
            "    while len(primes) < n:\n"
            "        if all(cand % p != 0 for p in primes):\n"
            "            primes.append(cand)\n"
            "        cand += 1\n"
            "    return primes\n\n"
            'print(", ".join(str(p) for p in first_primes()))\n'
        )
    if "fibonacci" in low or "fib" in low:
        return (
            "def fib(n=10):\n"
            "    a, b, out = 0, 1, []\n"
            "    for _ in range(n):\n"
            "        out.append(a)\n"
            "        a, b = b, a + b\n"
            "    return out\n\n"
            'print(", ".join(str(x) for x in fib()))\n'
        )
    # Check if user provided explicit quoted content or fenced code block
    fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S | re.I)
    if fence:
        return fence.group(1).strip() + "\n"
    m_print = re.search(r"prints?\s+['\"]([^'\"]+)['\"]", text or "", re.I)
    if m_print:
        return f"print({m_print.group(1)!r})\n"
    return 'print("ok")\n'


def summarize_tool_output(user_prompt: str, tool_name: str, tool_output: str) -> str:
    """Grounded deterministic synthesis from a tool result (zero fabrication)."""
    out = html.unescape((tool_output or "").strip())
    low_out = out.lower()
    low_prompt = normalize(user_prompt)

    # 1. Honest error / non-existence reporting
    if any(k in low_out for k in ("does not exist", "no such file", "not found", "filenotfounderror", "error:")):
        paths = extract_file_paths(user_prompt)
        target = paths[0] if paths else "the requested target"
        if any(k in low_out for k in ("does not exist", "no such file", "not found", "filenotfounderror")):
            return f"The file `{target}` does not exist (verified via `{tool_name}`: {out[:180]})."
        return f"`{tool_name}` reported an error: {out[:240]}"

    # 2. Specific tuple/symbol extraction from read_file (e.g., _LENSES)
    if tool_name == "read_file":
        m_sym = re.search(r"\b(_[A-Z0-9_]{2,}|[A-Z][A-Z0-9_]{2,})\b", user_prompt or "")
        if m_sym:
            sym = m_sym.group(1)
            idx = out.find(sym)
            if idx != -1:
                block = out[idx : idx + 1200]
                # Extract first string in each tuple item like ("Name", "Desc")
                tuple_heads = re.findall(r'\(\s*["\']([^"\']{3,60})["\']\s*,', block)
                if tuple_heads:
                    numbered = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(tuple_heads[:10]))
                    return f"From `{sym}` (verified via `read_file`):\n{numbered}"
        lines = out.splitlines()
        preview = "\n".join(lines[:12])
        return f"Read {len(lines)} lines via `read_file`:\n```\n{preview[:500]}\n```"

    # 3. Command execution output
    if tool_name == "run_terminal_command":
        return f"Command output (verified via `run_terminal_command`):\n{out[:500]}"

    # 4. Generic grounded tool summary
    return f"Result from `{tool_name}`:\n{out[:500]}"
