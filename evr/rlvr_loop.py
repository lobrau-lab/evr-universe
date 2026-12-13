#!/usr/bin/env python3
"""Run explicit local verify/distill batches; nothing runs in the background."""

import argparse
import fcntl
import itertools
import json
import math
import os
import shutil
import stat
import sys
import tempfile
import threading
from pathlib import Path

from evr.corpus import is_safe_text, write_corpus
from evr.verifier import is_safe_candidate, verify_task

_TRACE_LOCK = threading.Lock()
TRACE_FORMAT = "evr-verified-trace-v1"
MAX_TASKS_PER_BATCH = 16
MAX_DISTILL_TRACES = 16
MAX_CANDIDATES_PER_TASK = 4


def load_manifest():
    path = Path(__file__).with_name("rlvr_manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("format") != "evr-rlvr-manifest-v1" or
            manifest.get("reward_on_verifier_pass") != 1.0 or
            manifest.get("reward_otherwise") != 0.0):
        raise ValueError("invalid RLVR manifest")
    return manifest


def append_verified_trace(path, task, candidate):
    try:
        task_json = json.dumps(task, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if not is_safe_text(task_json) or not is_safe_candidate(candidate):
            return False
        result = verify_task(task, candidate)
        if not result.passed or result.reward != 1.0:
            return False
        prompt = task.get("prompt", "")
        if not isinstance(prompt, str):
            return False
        prompt = prompt.replace("<|", "&lt;|")
        text = f"<|usr|>{prompt}<|eom|><|evr|>{candidate}<|verify|>PASS<|eom|>"
        record = {
            "format": TRACE_FORMAT,
            "reward": 1.0,
            "task": task,
            "candidate": candidate,
            "verifier_reason": result.reason,
            "text": text,
        }
        line = (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        if len(line) > 2 * (1 << 20) or not is_safe_text(line.decode("utf-8")):
            return False
        path = Path(path)
        flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        with _TRACE_LOCK:
            descriptor = os.open(path, flags, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                info = os.fstat(descriptor)
                if not stat.S_ISREG(info.st_mode) or info.st_size + len(line) > 32 << 20:
                    return False
                existing = os.pread(descriptor, info.st_size, 0)
                if not is_safe_text(existing.decode("utf-8")):
                    return False
                for existing_line in existing.splitlines():
                    if not existing_line:
                        continue
                    prior = json.loads(existing_line)
                    prior_task = json.dumps(
                        prior.get("task"), ensure_ascii=False, separators=(",", ":"), allow_nan=False
                    ) if isinstance(prior, dict) else ""
                    if (not isinstance(prior, dict) or prior.get("format") != TRACE_FORMAT or
                            type(prior.get("reward")) not in (int, float) or prior["reward"] != 1.0 or
                            not is_safe_text(prior_task) or
                            not is_safe_candidate(prior.get("candidate", ""))):
                        return False
                os.fchmod(descriptor, 0o600)
                view = memoryview(line)
                while view:
                    written = os.write(descriptor, view)
                    if written <= 0:
                        return False
                    view = view[written:]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return True
    except (OSError, TypeError, ValueError, UnicodeError, json.JSONDecodeError):
        return False


def load_verified_traces(path):
    from evr.verifier import verify_task

    path = Path(path)
    if not path.exists() or path.is_symlink():
        return []
    records = []
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return []
    with os.fdopen(descriptor, encoding="utf-8") as source:
        fcntl.flock(source.fileno(), fcntl.LOCK_SH)
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 32 << 20:
            return []
        for line_number, line in enumerate(source):
            if line_number >= 1024:
                break
            if len(line) > 2 * (1 << 20):
                continue
            try:
                record = json.loads(line)
                reward = record.get("reward")
                task = record["task"]
                candidate = record.get("candidate", "")
                prompt = task.get("prompt", "")
                if (record.get("format") != TRACE_FORMAT or type(reward) not in (int, float) or
                        reward != 1.0 or not isinstance(prompt, str) or
                        not is_safe_candidate(candidate)):
                    continue
                expected_text = f"<|usr|>{prompt.replace('<|', '&lt;|')}<|eom|><|evr|>{candidate}<|verify|>PASS<|eom|>"
                if record.get("text") == expected_text and is_safe_candidate(expected_text):
                    records.append((task, candidate, record["text"]))
            except (AttributeError, KeyError, json.JSONDecodeError, OSError, TypeError):
                continue
    texts = []
    for task, candidate, text in records[-MAX_DISTILL_TRACES:]:
        if verify_task(task, candidate).passed:
            texts.append(text)
    return texts


def run_batch(tasks, generator, trace_path):
    passed = 0
    rejected = 0
    errors = 0
    for task in itertools.islice(tasks, MAX_TASKS_PER_BATCH):
        if not isinstance(task, dict) or not is_safe_text(json.dumps(task, ensure_ascii=False, default=str)):
            rejected += 1
            continue
        prompt = task.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            rejected += 1
            continue
        try:
            generated = generator(prompt)
        except Exception as exc:
            # A crashed generator is not a failed candidate: saying so is the only
            # way an RLVR run can be debugged without editing this file.
            errors += 1
            print(f"generator failed for task {task.get('template') or task.get('kind', '?')}: {exc}",
                  file=sys.stderr)
            continue
        candidates = generated if isinstance(generated, (list, tuple)) else [generated]
        verified = False
        for candidate in candidates[:MAX_CANDIDATES_PER_TASK]:
            if append_verified_trace(trace_path, task, candidate):
                verified = True
                break
        if verified:
            passed += 1
        else:
            rejected += 1
    return {"passed": passed, "rejected": rejected, "generator_errors": errors}


def generate_candidates(weights_path, tokenizer_path, prompt, max_tokens=64, model_path=None,
                        samples=1, seed=7, temperature=0.7):
    import mlx.core as mx
    import numpy as np

    from evr.export_evrbin import load_evrbin_metadata
    from evr.tokenizer import ByteBPETokenizer
    from evr.train import EVRModel

    if (not isinstance(prompt, str) or not is_safe_candidate(prompt) or
            not 1 <= max_tokens <= 128 or not 1 <= samples <= MAX_CANDIDATES_PER_TASK or
            not 0 < temperature <= 2):
        raise ValueError("unsafe prompt or generation limit")
    if model_path is None:
        raise ValueError("the exported model is required to determine its architecture")
    architecture = load_evrbin_metadata(model_path)["metadata"]["architecture"]
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    with np.load(weights_path, allow_pickle=False) as archive:
        if "embedding.weight" not in archive:
            raise ValueError("checkpoint has no embedding table")
        hidden_size = archive["embedding.weight"].shape[1]
        weights = [(name, mx.array(archive[name])) for name in archive.files]
    if hidden_size != architecture.get("hidden_size"):
        raise ValueError("checkpoint and exported model dimensions differ")
    model = EVRModel(
        tokenizer.vocab_size, hidden_size,
        n_layers=architecture["num_layers"], n_heads=architecture["num_heads"],
        ffn_hidden_size=architecture.get("ffn_hidden_size"),
    )
    model.load_weights(weights, strict=True)
    model.eval()
    tokens = (
        tokenizer.encode("<|usr|>")
        + tokenizer.encode_untrusted_text(prompt)
        + tokenizer.encode("<|eom|><|evr|>")
    )
    if not tokens or len(tokens) > 1024:
        raise ValueError("prompt exceeds the generation token limit")
    stop_ids = {tokenizer.encode("<|eom|>")[0], tokenizer.encode("<|verify|>")[0]}
    candidates = []
    for sample_index in range(samples):
        mx.random.seed(seed + sample_index)
        sequence = list(tokens)
        generated = []
        for _ in range(max_tokens):
            logits = model(mx.array(sequence, dtype=mx.int32))
            mx.eval(logits)
            last_logits = np.asarray(logits[-1], dtype=np.float32)
            if not np.isfinite(last_logits).all():
                break
            next_id = int(np.asarray(mx.random.categorical(logits[-1] / temperature)))
            if next_id in stop_ids:
                break
            generated.append(next_id)
            sequence.append(next_id)
        candidates.append(tokenizer.decode(generated))
    return candidates


def generate_candidate(weights_path, tokenizer_path, prompt, max_tokens=64, model_path=None, seed=7):
    return generate_candidates(
        weights_path, tokenizer_path, prompt, max_tokens, model_path,
        samples=1, seed=seed,
    )[0]


def distill_verified_traces(
    traces_path, weights_path, tokenizer_path, output_path, seed=7,
    max_steps=20, max_loss_increase=0.05, learning_rate=1e-4,
):
    from types import SimpleNamespace

    import numpy as np

    from evr.export_evrbin import export_model, load_evrbin_metadata
    from evr.train import TrainingRejected, train

    if (not 1 <= max_steps <= 20 or max_loss_increase < 0 or
            not math.isfinite(max_loss_increase)):
        return False
    texts = load_verified_traces(traces_path)
    if not texts:
        return False
    weights_path, tokenizer_path, output_path = map(Path, (weights_path, tokenizer_path, output_path))
    if weights_path.is_symlink() or output_path.is_symlink() or not output_path.is_file():
        return False
    architecture = load_evrbin_metadata(output_path)["metadata"]["architecture"]
    with tempfile.TemporaryDirectory(prefix="evr-rlvr-") as directory:
        directory = Path(directory)
        corpus_path = directory / "verified.jsonl"
        write_corpus(texts, corpus_path)
        backup_weights = directory / "model.npz"
        shutil.copy2(weights_path, backup_weights)
        previous_model = directory / "model.evrbin"
        had_model = output_path.exists()
        if had_model:
            shutil.copy2(output_path, previous_model)
        with np.load(weights_path, allow_pickle=False) as checkpoint:
            hidden = int(checkpoint["embedding.weight"].shape[1])
        if hidden != architecture["hidden_size"]:
            return False
        args = SimpleNamespace(
            corpus=corpus_path, tokenizer=tokenizer_path, weights=weights_path,
            vocab_size=0, hidden_size=hidden, n_layers=architecture["num_layers"],
            n_heads=architecture["num_heads"], block_size=16, epochs=1,
            max_steps=max_steps, eval_batches=4, learning_rate=learning_rate,
            anchor_strength=1e-4, max_grad_norm=1.0, seed=seed, force=True,
            resume=True, max_loss_increase=max_loss_increase,
        )
        try:
            train(args)
            export_model(
                weights_path, tokenizer_path, output_path,
                hidden, architecture["state_size"],
                num_layers=architecture["num_layers"],
                num_heads=architecture["num_heads"],
                force=True,
            )
        except (OSError, ValueError, FloatingPointError, TrainingRejected):
            os.replace(backup_weights, weights_path)
            if had_model:
                os.replace(previous_model, output_path)
            elif output_path.exists():
                output_path.unlink()
            return False
    return True


def main():
    manifest = load_manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True, help="JSONL tasks with a verifier specification")
    parser.add_argument("--weights", type=Path, default=Path("evr/model.npz"))
    parser.add_argument("--tokenizer", type=Path, default=Path("evr/tokenizer.json"))
    parser.add_argument("--traces", type=Path, default=Path("evr/verified_traces.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("evr/model.evrbin"))
    parser.add_argument("--max-tasks", type=int, default=manifest["max_tasks_per_run"])
    parser.add_argument("--max-tokens", type=int, default=manifest["max_generated_tokens"])
    parser.add_argument("--samples", type=int, default=manifest["candidate_samples_per_task"])
    parser.add_argument("--max-steps", type=int, default=manifest["max_training_steps"])
    args = parser.parse_args()
    if (not 1 <= args.max_tasks <= MAX_TASKS_PER_BATCH or not 1 <= args.max_tokens <= 128 or
            not 1 <= args.samples <= MAX_CANDIDATES_PER_TASK or not 1 <= args.max_steps <= 20):
        parser.error("task, token, and training-step limits exceeded")
    if not args.tasks.is_file() or args.tasks.stat().st_size > 16 * (1 << 20):
        parser.error("task file is missing or larger than 16 MiB")
    tasks = []
    with args.tasks.open(encoding="utf-8") as source:
        for line in source:
            if len(tasks) >= args.max_tasks:
                break
            if len(line.encode("utf-8")) > 1 * (1 << 20):
                continue
            if line.strip():
                try:
                    tasks.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    generator = lambda prompt: generate_candidates(
        args.weights, args.tokenizer, prompt, args.max_tokens, model_path=args.output,
        samples=args.samples, seed=manifest["seed"],
    )
    summary = run_batch(tasks, generator, args.traces)
    print(json.dumps(summary, sort_keys=True))
    if summary["passed"]:
        updated = distill_verified_traces(
            args.traces, args.weights, args.tokenizer, args.output,
            seed=manifest["seed"], max_steps=args.max_steps,
            max_loss_increase=manifest["max_loss_increase"],
            learning_rate=manifest["initial_learning_rate"],
        )
        if not updated:
            parser.error("verified traces were not distillable; previous checkpoint retained")


if __name__ == "__main__":
    main()
