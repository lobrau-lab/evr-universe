#!/usr/bin/env python3
"""Generate bounded EVR training examples from a local OpenAI-compatible teacher.

The teacher is used as a data generator, not as an authority. Inputs are
limited to explicitly selected safe files, outputs are validated, and the
resulting JSONL should be reviewed before training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

from evr.corpus import is_english_only_text, is_safe_text, iter_repo_files, load_local_text


MAX_RESPONSE_BYTES = 256 << 10
DEFAULT_SYSTEM = (
    "You are a training-data writer for a local English-only language model. "
    "Use only the supplied source excerpt. Do not invent facts, secrets, paths, or results. "
    'Return exactly one JSON object with string fields question, answer, verify, and route. '
    'The route must be "chat" for conversation, explanation, or creative writing, '
    'or "code" for programming, debugging, scripting, macOS, or system tasks. '
    "Do not include hidden chain-of-thought; provide a concise answer or a short observable procedure."
)

ROUTES = ("chat", "code")


def source_chunks(paths: Iterable[Path], max_chars: int = 2400) -> Iterable[str]:
    seen: set[str] = set()
    for path in paths:
        loaded = load_local_text(path)
        items = loaded if isinstance(loaded, list) else ([loaded] if loaded else [])
        for item in items:
            if not isinstance(item, str):
                continue
            text = item.strip()
            if not text or not is_safe_text(text) or not is_english_only_text(text):
                continue
            for start in range(0, len(text), max_chars):
                chunk = text[start : start + max_chars].strip()
                if chunk and chunk not in seen:
                    seen.add(chunk)
                    yield chunk


class TeacherClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, source: str, system: str = DEFAULT_SYSTEM) -> str:
        request_body = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": f"SOURCE EXCERPT:\n\n{source}"},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(request_body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = response.read(MAX_RESPONSE_BYTES + 1)
        except (OSError, urllib.error.URLError) as error:
            raise RuntimeError(f"teacher request failed: {error}") from error
        if len(data) > MAX_RESPONSE_BYTES:
            raise RuntimeError("teacher response exceeded the size limit")
        try:
            payload = json.loads(data)
            return str(payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"teacher returned an invalid chat response: {error}") from error


def parse_example(raw: str) -> dict[str, str] | None:
    candidate = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)
    else:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start : end + 1]
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict):
        return None
    question = str(value.get("question", "")).strip()
    answer = str(value.get("answer", "")).strip()
    # A missing verify claim is never upgraded to PASS: the record stays
    # flagged for human review instead of asserting a check that did not run.
    verify = str(value.get("verify", "")).strip() or "human_review_required"
    route = str(value.get("route", "")).strip().lower()
    if route not in ROUTES:
        return None
    if not question or not answer or not is_safe_text(question + "\n" + answer):
        return None
    if not is_english_only_text(question + "\n" + answer):
        return None
    return {"question": question, "answer": answer, "verify": verify, "route": route}


def verification_label(example: dict[str, str]) -> str:
    """Honest verification basis for a teacher record.

    The teacher's own verify token is a self-report, not a deterministic
    check, so records also carry the human-review requirement explicitly.
    """
    verify = example.get("verify", "")
    if verify == "human_review_required":
        return "human_review_required"
    return f"teacher_reported={verify};human_review_required"


def provenance_hash(source_chunk: str, teacher_model: str, question: str) -> str:
    payload = f"{source_chunk}\n{teacher_model}\n{question}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def format_example(example: dict[str, str]) -> str:
    return (
        "<|sys|>Answer from the supplied verified source context. State uncertainty when evidence is missing."
        f"<|eom|><|usr|>{example['question']}<|eom|><|evr|>{example['answer']}"
        f"<|verify|>{example['verify']}<|eom|>"
    )


def distill(
    sources: list[Path],
    output: Path,
    base_url: str,
    model: str,
    api_key: str = "",
    max_examples: int = 100,
    max_chars: int = 2400,
    seed: int = 7,
    append: bool = False,
) -> int:
    if max_examples < 1:
        raise ValueError("max_examples must be positive")
    chunks = list(source_chunks(sources, max_chars=max_chars))
    if not chunks:
        raise ValueError("no safe English source chunks were found")
    random.Random(seed).shuffle(chunks)
    client = TeacherClient(base_url, model, api_key)
    records: list[dict] = []
    seen: set[str] = set()
    if append and output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                text = record.get("text") if isinstance(record, dict) else None
            except json.JSONDecodeError:
                continue
            if isinstance(text, str) and text not in seen:
                seen.add(text)
                records.append(record)
    target = min(max_examples, len(chunks) + len(records))
    print(f"starting distillation: {len(chunks)} chunks, target {target} examples via {model}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    wrote_header = False
    for idx, chunk in enumerate(chunks, 1):
        if len(records) >= max_examples:
            break
        try:
            example = parse_example(client.complete(chunk))
        except RuntimeError as error:
            print(f"[{idx}/{len(chunks)}] skip teacher response: {error}", flush=True)
            continue
        if example is None:
            print(f"[{idx}/{len(chunks)}] skip teacher response: expected a safe JSON training example", flush=True)
            continue
        text = format_example(example)
        if text not in seen:
            seen.add(text)
            records.append({
                "text": text,
                "prompt": example["question"],
                "answer": example["answer"],
                "route": example["route"],
                "source": hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
                "verification": verification_label(example),
                "teacher_model": model,
                "provenance_hash": provenance_hash(chunk, model, example["question"]),
            })
            if not wrote_header:
                output.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
                wrote_header = True
            else:
                with output.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(records[-1], ensure_ascii=False) + "\n")
            print(f"[{len(records)}/{target}] wrote example (chunk {idx}/{len(chunks)})", flush=True)
    if not records:
        raise RuntimeError("teacher produced no usable examples")
    if not wrote_header:
        output.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    print(f"wrote {len(records)} examples to {output}")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, default=[])
    parser.add_argument("--source-dir", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=Path("evr/corpus.distilled.jsonl"))
    parser.add_argument("--base-url", default=os.environ.get("EVR_TEACHER_URL", "http://127.0.0.1:8080/v1"),
                        help="teacher endpoint; the sole EVR gateway evrd (override only for a provider registered behind evrd)")
    parser.add_argument("--model", default=os.environ.get("EVR_TEACHER_MODEL", ""))
    parser.add_argument("--api-key-env", default="EVR_TEACHER_API_KEY")
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--max-chars", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    if not args.model:
        parser.error("--model or EVR_TEACHER_MODEL is required")
    paths = list(args.source)
    for source_dir in args.source_dir:
        paths.extend(iter_repo_files(source_dir))
    if not paths:
        parser.error("provide at least one --source or --source-dir")
    api_key = os.environ.get(args.api_key_env, "") or os.environ.get("EVR_AUTH_TOKEN", "")
    if not api_key:
        auth_file = Path.home() / ".evr" / "auth_token"
        if auth_file.is_file():
            api_key = auth_file.read_text(encoding="utf-8").strip()
    try:
        distill(paths, args.output, args.base_url, args.model, api_key, args.max_examples, args.max_chars, args.seed, args.append)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
