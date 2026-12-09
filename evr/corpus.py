#!/usr/bin/env python3
"""Generate a diverse synthetic curriculum plus explicitly selected local text/code."""

import argparse
import json
import re
from pathlib import Path

MAX_SOURCE_BYTES = 2 << 20
ALLOWED_SUFFIXES = {".md", ".txt", ".py", ".go", ".cpp", ".h", ".metal", ".jsonl"}
BLOCKED_NAME_PARTS = {"secret", "credential", "token", "password", "private_key", "id_rsa", "id_ed25519"}
SKIP_DIR_NAMES = {".git", "venv", "venv314", "node_modules", "__pycache__", "target", "dist", "build", "DeepClaw_Models"}
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
SECRET_RE = re.compile(
    r"(?im)(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|"
    r"password|passwd|authorization)\s*[:=]\s*['\"]?[A-Za-z0-9_./+=:-]{8,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bBearer\s+[A-Za-z0-9._~+/-]{20,}|\bsk-[A-Za-z0-9]{20,}"
    r"|\bxox[baprs]-[A-Za-z0-9-]{20,}"
    r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"
)

SYNTHETIC = (
    "<|sys|>Answer using only the supplied problem statement.<|eom|>",
    "<|usr|>If A implies B and A is true, what follows?<|eom|><|evr|>B follows by modus ponens.<|verify|>PASS<|eom|>",
    "<|usr|>Compute 17 + 25.<|eom|><|evr|>42<|verify|>PASS<|eom|>",
    "<|usr|>A list is empty. What is its length?<|eom|><|evr|>0<|verify|>PASS<|eom|>",
    "<|usr|>Write a function signature for adding two integers.<|eom|><|evr|>func add(a int, b int) int<|verify|>CHECK_TYPES<|eom|>",
    "<|usr|>What is the next state after idle receives start?<|eom|><|evr|>running<|verify|>CHECK_TRANSITION<|eom|>",
    '{"state":"idle","event":"start","next":"running"}',
    '{"action":"move","direction":"north","confirmed":false}',
    "A transition is valid only when its source state and event are defined.",
    "A verifier reports evidence; it does not turn a candidate into trusted code.",
    "<|usr|>Say hello.<|eom|><|evr|>Hello.<|verify|>PASS<|eom|>",
    "When evidence is missing, state the uncertainty instead of inventing facts.",
    "<|sys|>You are EVR, a local-first recurrent model. Be concise and accurate.<|eom|><|usr|>Who are you?<|eom|><|evr|>I am EVR, an Epistemic Vector-Recurrent model running locally.<|eom|>",
    "<|usr|>What is the capital of France, and are you connected to the internet?<|eom|><|evr|>The capital of France is Paris. I run offline locally with no internet access.<|eom|>",
    "<|usr|>What is my current bank balance?<|eom|><|evr|>I cannot verify that because no account data was provided.<|eom|>",
)


def load_local_text(path):
    path = Path(path)
    if path.is_symlink() or path.suffix.lower() not in ALLOWED_SUFFIXES:
        return None
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None
    if any(part.startswith(".") for part in resolved.parts if part not in {"/", "."}):
        return None
    if any(blocked in part.lower() for part in resolved.parts for blocked in BLOCKED_NAME_PARTS):
        return None
    try:
        if not resolved.is_file() or resolved.stat().st_size > MAX_SOURCE_BYTES:
            return None
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if path.suffix.lower() == ".jsonl":
        lines = []
        for raw in text.splitlines():
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                item = row.get("text") if isinstance(row, dict) else None
                if isinstance(item, str) and item.strip() and is_safe_text(item):
                    lines.append(item.strip())
            except json.JSONDecodeError:
                continue
        return lines or None
    if not is_safe_text(text):
        return None
    return text.strip() or None


def is_safe_text(text):
    return not SECRET_RE.search(text) and not EMAIL_RE.search(text)


def is_english_only_text(text):
    if not text:
        return False
    non_ascii = sum(1 for ch in text if ord(ch) > 127 and ch not in "—–‘’“”•…→←↔°±×÷")
    return (non_ascii / max(1, len(text))) <= 0.01


def iter_repo_files(root_dir):
    root = Path(root_dir)
    if not root.is_dir():
        return []
    paths = []
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIR_NAMES or part.startswith(".") for part in path.parts[len(root.parts):]):
            continue
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in ALLOWED_SUFFIXES:
            paths.append(path)
    return paths


def english_nova_curriculum():
    persona = (
        "You are EVR, an English-only local-first recurrent model. Be deterministic, decisive, and daring, "
        "and speak only verified truth. Never bluff, guess, or fabricate file paths, metrics, or runtime state. "
        "If evidence is missing, state the exact gap and what verifies it."
    )
    return [
        f"<|sys|>{persona}<|eom|><|usr|>Who are you and how do you operate?<|eom|><|evr|>I am EVR, an English-only Epistemic Vector-Recurrent model. I run locally, verify before claiming, and never bluff when evidence is missing.<|verify|>PASS<|eom|>",
        f"<|sys|>{persona}<|eom|><|usr|>Did the test suite pass if we haven't run it yet?<|eom|><|evr|>No. Unrun tests have no verified pass state. Run the suite first and inspect the exit code.<|verify|>PASS<|eom|>",
        f"<|sys|>{persona}<|eom|><|usr|>How should we build a new feature without over-engineering?<|eom|><|evr|>Follow the ponytail ladder: question if it needs to exist (YAGNI), reuse the existing codebase, prefer stdlib and native platform primitives, and write the shortest working implementation.<|verify|>PASS<|eom|>",
        f"<|sys|>{persona}<|eom|><|usr|>Should we truncate a long implementation with TODO placeholders?<|eom|><|evr|>Never. Output complete, implementation-ready code without placeholders or truncation.<|verify|>PASS<|eom|>",
        "<|usr|>How do I check Nova-Claw hardware, supervisor, and active model status?<|eom|><|evr|>Run `claw status` (which wraps `nova.py status`). Inside the Mission Control HUD (`claw hud` / `claw-hud`), run `/status`.<|verify|>PASS<|eom|>",
        "<|usr|>How do I launch the Nova-Claw HUD and what slash commands does it support?<|eom|><|evr|>Run `claw hud` to launch `claw-hud`. Supported slash commands: `/status`, `/note <text>`, `/model [name|list]`, `/jobs`, `/clear`, `/help`, and `/exit`.<|verify|>PASS<|eom|>",
        "<|usr|>How do I send a single non-interactive prompt or start voice/REPL mode with claw?<|eom|><|evr|>Use `claw ask \"<prompt>\"` for a single prompt, `claw repl` for interactive text, or `claw live` / `claw repl --voice --whisper-model base.en --voice-clone-model mlx-community/F5-TTS` for vocal sessions.<|verify|>PASS<|eom|>",
        "<|usr|>How do I list, switch, or download models in Nova-Claw?<|eom|><|evr|>Run `claw model list`, `claw model select <family_or_repo>`, or `claw download-model <key> --model-revision <commit-sha>`.<|verify|>PASS<|eom|>",
        "<|usr|>How do I inspect, resume, or discard paused Nova-Claw jobs?<|eom|><|evr|>Run `claw jobs --status PAUSED` (or `claw job`), `claw continue <task-id>` to resume a checkpointed task, and `claw discard-task <task-id>` to drop it.<|verify|>PASS<|eom|>",
        "<|usr|>Where does Nova-Claw store notes, research reports, and its P0 Metal lease socket?<|eom|><|evr|>Notes go to `~/Desktop/DeepClaw_Notes` via `claw note \"<text>\"` or `/note`. Research reports go under `~/Desktop/Nova-Claw_Research` with a `SUMMARY.md` index. The P0 Supervisor coordinates exclusive Metal leases over `~/.deepclaw/supervisor.sock`.<|verify|>PASS<|eom|>",
        "<|usr|>How do I run Nova-Claw diagnostics, memory search, and the A2A daemon?<|eom|><|evr|>Run `claw doctor` for diagnostics, `claw benchmark` for harness checks, `claw memory <query>` to search memory, `claw agent-card` for the A2A card, and `claw serve-a2a` to start the A2A server.<|verify|>PASS<|eom|>",
        "<|usr|>Write a verse in a raw, grunge-anime industrial alt-rock style about building local AI in the dark.<|eom|><|evr|>Copper hums beneath the floorboards, cold static in the glass / Twenty-four frames of flicker while the cloud-bound empires pass / No rented throat, no borrowed pulse, just silicon and grit / Lock the gate at minus-one, let the local engine spit.<|verify|>PASS<|eom|>",
        "<|usr|>What are the locked audio and video pipeline specs for LTX-2 / ACE-Step studio work?<|eom|><|evr|>Audio ceiling: -14 LUFS integrated, -1.0 dBFS true peak. Video: 24 fps at 1280x736 (snapped to multiples of 32) with 8N+1 frame chunking and deterministic FFmpeg compositing.<|verify|>PASS<|eom|>",
    ]


def synthetic_corpus():
    samples = list(SYNTHETIC)
    for index in range(512):
        left = (index * 37 + 11) % 997
        right = (index * 73 + 19) % 991
        small_a = (index % 29) + 2
        small_b = ((index * 7) % 19) + 2
        p_val = bool(index % 2)
        q_val = bool((index // 2) % 2)
        implies_val = (not p_val) or q_val
        samples.extend((
            f"<|usr|>Compute {left} + {right}.<|eom|><|evr|>{left + right}<|verify|>PASS<|eom|>",
            f"<|usr|>Compute {left} - {right}.<|eom|><|evr|>{left - right}<|verify|>PASS<|eom|>",
            f"<|usr|>Compute {small_a} * {small_b}.<|eom|><|evr|>{small_a * small_b}<|verify|>PASS<|eom|>",
            f"<|usr|>Evaluate ({p_val} AND {q_val}) and ({p_val} IMPLIES {q_val}).<|eom|>"
            f"<|evr|>AND={p_val and q_val}, IMPLIES={implies_val}<|verify|>PASS<|eom|>",
            f"<|usr|>If state idle_{index} receives event start_{index}, what is next?<|eom|>"
            f"<|evr|>running_{index}<|verify|>PASS<|eom|>",
            f"<|usr|>Write add_{index} in Go.<|eom|>"
            f"<|evr|>func add_{index}(a int, b int) int {{ return a + b }}<|verify|>CHECK_TYPES<|eom|>",
            f"<|usr|>Write a Python function square_{index}(x) returning x * x.<|eom|>"
            f"<|evr|>def square_{index}(x):\n    return x * x<|verify|>PASS<|eom|>",
            f"<|sys|>Return compact JSON only.<|eom|><|usr|>Emit OSC state {index}.<|eom|><|evr|>"
            + json.dumps({
                "state": f"idle_{index}", "event": f"start_{index}",
                "next": f"running_{index}", "action": "send_osc",
                "osc_path": f"/avatar/parameters/state_{index}",
            }, separators=(",", ":"), sort_keys=True) + "<|eom|>",
            f"<|usr|>Remember code_{index} = {left}.<|eom|><|evr|>Stored code_{index} = {left}.<|eom|>"
            f"<|usr|>What is code_{index}?<|eom|><|evr|>code_{index} is {left}.<|eom|>",
            f"A verifier accepts example {index} only when the exact expected state and result match.",
        ))
    return samples


def generate_corpus(source_paths=(), source_dirs=(), english_only=False, include_nova_curriculum=True):
    texts = synthetic_corpus()
    if include_nova_curriculum:
        texts.extend(english_nova_curriculum())
    all_paths = list(source_paths)
    for directory in source_dirs:
        all_paths.extend(iter_repo_files(directory))
    seen = set()
    for path in all_paths:
        loaded = load_local_text(path)
        items = loaded if isinstance(loaded, list) else ([loaded] if loaded else [])
        for item in items:
            if english_only and not is_english_only_text(item):
                continue
            if item not in seen:
                seen.add(item)
                texts.append(item)
    return texts


def write_corpus(texts, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in texts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, default=[], help="explicit local .md/.txt/.py/.go/.cpp/.h/.metal/.jsonl input (repeatable)")
    parser.add_argument("--source-dir", action="append", type=Path, default=[], help="recursively ingest safe text/code files from a local project directory (repeatable)")
    parser.add_argument("--english-only", action="store_true", help="filter ingested files to English + ASCII/code only")
    parser.add_argument("--no-nova-curriculum", action="store_true", help="omit built-in EVR personality and Nova-Claw curriculum")
    parser.add_argument("--output", type=Path, default=Path("evr/corpus.generated.jsonl"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        parser.error(f"{args.output} exists; pass --force to replace it")
    texts = generate_corpus(
        args.source,
        source_dirs=args.source_dir,
        english_only=args.english_only,
        include_nova_curriculum=not args.no_nova_curriculum,
    )
    write_corpus(texts, args.output)
    print(f"wrote {len(texts)} examples to {args.output}; inspect before training")


if __name__ == "__main__":
    main()
