#!/usr/bin/env python3
"""Teacher-guided progressive distillation, English-only parameter reallocation,
macOS Tahoe knowledge collection, and disk-chunked SCALE growth for Model A & Model B.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from evr.distill import TeacherClient, format_example, parse_example, provenance_hash, source_chunks, verification_label
from evr.export_evrbin import export_model
from evr.train import train as evr_train


@dataclass(frozen=True)
class ModelBlueprint:
    name: str
    role: str
    vocab_size: int
    seed_hidden_size: int
    seed_layers: int
    seed_heads: int
    target_hidden_size: int
    target_layers: int
    target_heads: int
    target_ffn_size: int
    multilingual_baseline_vocab: int = 128000


MODEL_A_CHAT = ModelBlueprint(
    name="evr-model-a-chat",
    role="English-only conversation and creative writing",
    vocab_size=24576,
    seed_hidden_size=384,
    seed_layers=8,
    seed_heads=6,
    target_hidden_size=4096,
    target_layers=42,
    target_heads=64,
    target_ffn_size=14336,
)

MODEL_B_CODE = ModelBlueprint(
    name="evr-model-b-code",
    role="Coding, math, scripting, app-building, and macOS Tahoe system knowledge",
    vocab_size=32768,
    seed_hidden_size=384,
    seed_layers=8,
    seed_heads=6,
    target_hidden_size=4096,
    target_layers=42,
    target_heads=64,
    target_ffn_size=14336,
)

BLUEPRINTS = {"model-a": MODEL_A_CHAT, "model-b": MODEL_B_CODE}

GROWTH_STAGES: tuple[Dict[str, int], ...] = (
    {"stage": 1, "hidden_size": 384, "n_layers": 8, "n_heads": 6},
    {"stage": 2, "hidden_size": 768, "n_layers": 12, "n_heads": 12},
    {"stage": 3, "hidden_size": 1536, "n_layers": 20, "n_heads": 24},
    {"stage": 4, "hidden_size": 3072, "n_layers": 32, "n_heads": 48},
    {"stage": 5, "hidden_size": 4096, "n_layers": 42, "n_heads": 64},
)


def _layer_params(hidden: int, ffn: int) -> int:
    return 7 * hidden * hidden + 7 * hidden + 3 * hidden * ffn


def reallocation_report(bp: ModelBlueprint) -> Dict[str, Any]:
    """Calculate exact embedding/lm_head parameters freed by English-only vocab and reinvested into depth."""
    freed_tokens = bp.multilingual_baseline_vocab - bp.vocab_size
    freed_embed_params = 2 * freed_tokens * bp.target_hidden_size
    per_layer = _layer_params(bp.target_hidden_size, bp.target_ffn_size)
    extra_layers = freed_embed_params // per_layer
    total_target_params = (
        2 * bp.vocab_size * bp.target_hidden_size
        + bp.target_layers * per_layer
    )
    return {
        "name": bp.name,
        "role": bp.role,
        "vocab_size": bp.vocab_size,
        "multilingual_baseline_vocab": bp.multilingual_baseline_vocab,
        "freed_vocab_parameters": freed_embed_params,
        "reinvested_equivalent_layers": int(extra_layers),
        "total_target_parameters": total_target_params,
        "estimated_bf16_gb": round((total_target_params * 2) / (1 << 30), 2),
        "estimated_int8_gb": round(total_target_params / (1 << 30), 2),
        "estimated_int4_gb": round((total_target_params * 0.5) / (1 << 30), 2),
    }


def _capture_local_cmd(argv: Sequence[str], max_chars: int = 600) -> Optional[str]:
    try:
        proc = subprocess.run(list(argv), capture_output=True, text=True, timeout=3)
        out = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode == 0 and out:
            return out[:max_chars]
    except Exception:
        pass
    return None


def collect_tahoe_corpus(output_path: Path) -> int:
    """Extract live macOS system command outputs with explicit provenance, plus tagged synthetic seed entries."""
    now_iso = datetime.now(timezone.utc).isoformat()
    rows: List[Dict[str, Any]] = [
        {
            "text": (
                "<|sys|>macOS Tahoe system facts.<|eom|><|usr|>What macOS version and architecture is this machine running?<|eom|>"
                f"<|evr|>macOS {platform.mac_ver()[0] or 'Tahoe'} ({platform.system()}) on {platform.machine()}.<|verify|>PASS<|eom|>"
            ),
            "provenance": "local_platform_probe",
            "captured_at": now_iso,
        }
    ]
    live_probes = [
        (["sw_vers"], "What does `sw_vers` report on this Mac?"),
        (["uname", "-a"], "What does `uname -a` report on this Mac?"),
        (["swift", "--version"], "What Swift toolchain version is installed on this Mac?"),
        (["xcodebuild", "-version"], "What Xcode version is installed on this Mac?"),
    ]
    for argv, prompt in live_probes:
        out = _capture_local_cmd(argv)
        if out:
            rows.append({
                "text": f"<|sys|>macOS Tahoe local probe.<|eom|><|usr|>{prompt}<|eom|><|evr|>{out}<|verify|>PASS<|eom|>",
                "provenance": "local_command_capture",
                "command": " ".join(argv),
                "captured_at": now_iso,
            })

    cli_cmds = [
        ("diskutil", "APFS volume, container, and disk management on macOS Tahoe."),
        ("launchctl", "Manage LaunchAgents, LaunchDaemons, and user background services."),
        ("defaults", "Read and write macOS property list (plist) domain preferences."),
        ("xcodebuild", "Build, archive, and test Xcode projects and Swift packages on macOS."),
        ("swift", "Compile and run Swift 6 / SwiftUI / Metal applications on Apple Silicon."),
        ("codesign", "Sign macOS binaries, app bundles, and hardened runtime entitlements."),
        ("spctl", "Manage Gatekeeper security assessment policies on macOS."),
        ("networksetup", "Configure Wi-Fi, DNS, proxies, and network services from Terminal."),
        ("tmutil", "Control Time Machine local snapshots and APFS backups."),
        ("caffeinate", "Prevent sleep during long training or inference runs on macOS."),
    ]
    for cmd, desc in cli_cmds:
        rows.append({
            "text": f"<|sys|>macOS Tahoe CLI reference.<|eom|><|usr|>How is `{cmd}` used on macOS Tahoe?<|eom|><|evr|>{desc}<|verify|>PASS<|eom|>",
            "provenance": "synthetic_seed",
            "captured_at": now_iso,
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def distill_from_teachers(
    sources: List[Path],
    output: Path,
    teachers: List[Dict[str, str]],
    max_examples: int = 100,
    max_chars: int = 2000,
) -> int:
    """Collect English training examples from OpenAI/Ollama/Gemini-compatible teachers with source provenance."""
    chunks = list(source_chunks(sources, max_chars=max_chars))
    if not chunks or not teachers:
        return 0
    clients = [
        (
            t["model"],
            TeacherClient(
                base_url=t["base_url"],
                model=t["model"],
                api_key=t.get("token", ""),
            ),
        )
        for t in teachers
    ]
    written = 0
    seen = set()
    now_iso = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as fh:
        for idx, chunk in enumerate(chunks):
            if written >= max_examples:
                break
            model_name, client = clients[idx % len(clients)]
            try:
                ex = parse_example(client.complete(chunk))
            except Exception:
                continue
            if ex is None:
                continue
            text = format_example(ex)
            if text in seen:
                continue
            seen.add(text)
            source_sha = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
            row = {
                "text": text,
                "prompt": ex["question"],
                "answer": ex["answer"],
                "route": ex["route"],
                "source": source_sha,
                "verification": verification_label(ex),
                "teacher_model": model_name,
                "provenance_hash": provenance_hash(chunk, model_name, ex["question"]),
                "provenance": "teacher_distillation",
                "source_sha256": source_sha,
                "captured_at": now_iso,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return written


def _chunk_corpus_files(corpus_path: Path, chunk_dir: Path, lines_per_chunk: int = 2500) -> List[Path]:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks: List[Path] = []
    buf: List[str] = []
    idx = 0
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            buf.append(line)
            if len(buf) >= lines_per_chunk:
                out = chunk_dir / f"chunk_{idx:04d}.jsonl"
                out.write_text("".join(buf), encoding="utf-8")
                chunks.append(out)
                buf.clear()
                idx += 1
    if buf:
        out = chunk_dir / f"chunk_{idx:04d}.jsonl"
        out.write_text("".join(buf), encoding="utf-8")
        chunks.append(out)
    return chunks


def quantize_npz_int8(weights_path: Path, quantized_path: Path) -> Dict[str, Any]:
    """Symmetric per-row int8 quantization of 2D+ weight tensors for compact 10-15 GB weight-class storage."""
    out: Dict[str, np.ndarray] = {}
    with np.load(weights_path, allow_pickle=False) as archive:
        for name in archive.files:
            arr = np.asarray(archive[name], dtype=np.float32)
            if arr.ndim >= 2:
                max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
                # float32 scales: a float16 scale underflows to 0.0 for rows whose
                # max_abs is under ~7.6e-6, and those rows then archive as all zeros.
                scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
                q = np.clip(np.round(arr / scale.astype(np.float32)), -127, 127).astype(np.int8)
                out[name] = q
                out[f"{name}.scale"] = scale
            else:
                out[name] = arr.astype(np.float16)
    quantized_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(quantized_path, **out)
    return {
        "format": "archival_int8_only",
        "runtime_loadable": False,
        "note": "Per-row int8 storage archive; native runtime (libevr.dylib) loads float32 .evrbin.",
        "weights_path": str(weights_path),
        "quantized_path": str(quantized_path),
        "fp32_bytes": weights_path.stat().st_size,
        "int8_bytes": quantized_path.stat().st_size,
    }


def run_progressive_stage(
    bp: ModelBlueprint,
    corpus_path: Path,
    work_dir: Path,
    *,
    vocab_size: Optional[int] = None,
    hidden_size: Optional[int] = None,
    n_layers: Optional[int] = None,
    n_heads: Optional[int] = None,
    target_layers: Optional[int] = None,
    block_size: int = 64,
    batch_size: int = 2,
    grad_accum: int = 2,
    tbptt_chunk: int = 32,
    max_steps_per_chunk: int = 10,
    expand_factor: float = 1.0,
    lines_per_chunk: int = 2500,
    dtype: str = "bf16",
    memory_budget_gb: float = 24.0,
    learning_rate: float = 1e-4,
    max_loss_increase: Optional[float] = None,
    train_last_layers: int = 0,
    run_id: Optional[str] = None,
    stage_id: Optional[str] = None,
    export_evrbin: bool = True,
    quantize_evrbin: str = "fp32",
    strict_vocab: bool = False,
    reset_norm_width: bool = False,
) -> Dict[str, Any]:
    """Train progressively over disk-streamed corpus chunks, optionally expanding width/depth and exporting .evrbin."""
    work_dir.mkdir(parents=True, exist_ok=True)
    weights_path = work_dir / f"{bp.name}.npz"
    tok_path = work_dir / f"{bp.name}.tokenizer.json"
    evrbin_path = work_dir / f"{bp.name}.evrbin"
    q_path = work_dir / f"{bp.name}.int8.npz"

    chunks = _chunk_corpus_files(corpus_path, work_dir / "chunks", lines_per_chunk=lines_per_chunk)
    if not chunks:
        raise ValueError(f"no records found in {corpus_path}")

    v_size = vocab_size or bp.vocab_size
    h_size = hidden_size or bp.seed_hidden_size
    layers = n_layers or bp.seed_layers
    heads = n_heads or bp.seed_heads
    eff_run_id = run_id or uuid.uuid4().hex[:12]

    last_step = 0
    for idx, chunk in enumerate(chunks):
        is_resume = idx > 0 or weights_path.is_file()
        apply_growth = is_resume and idx == 0
        args = argparse.Namespace(
            profile=None,
            corpus=chunk,
            tokenizer=tok_path,
            weights=weights_path,
            metrics_file=work_dir / f"{bp.name}.metrics.jsonl",
            vocab_size=v_size,
            hidden_size=h_size,
            n_layers=layers,
            n_heads=heads,
            target_layers=target_layers if apply_growth else None,
            ffn_hidden_size=None,
            dtype=dtype,
            memory_budget_gb=memory_budget_gb,
            block_size=block_size,
            batch_size=batch_size,
            grad_accum=grad_accum,
            epochs=1,
            max_steps=max_steps_per_chunk,
            warmup_steps=2,
            val_split=0.1,
            eval_batches=2,
            save_every=0,
            keep_checkpoints=2,
            learning_rate=learning_rate,
            anchor_strength=1e-5,
            max_grad_norm=1.0,
            seed=7 + idx,
            resume=is_resume,
            expand_factor=expand_factor if (apply_growth and expand_factor > 1.0) else 1.0,
            tbptt_chunk=tbptt_chunk,
            train_last_layers=train_last_layers,
            max_loss_increase=max_loss_increase,
            run_id=eff_run_id,
            stage_id=stage_id,
            strict_vocab=strict_vocab,
            reset_norm_width=reset_norm_width,
            force=True,
        )
        last_step = evr_train(args)

    meta_file = weights_path.with_suffix(".meta.json")
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    final_h = int(meta.get("hidden_size", h_size))
    final_l = int(meta.get("n_layers", layers))
    final_heads = int(meta.get("n_heads", heads))
    head_size = final_h // final_heads
    state_size = final_l * final_heads * head_size * head_size

    q_info = quantize_npz_int8(weights_path, q_path)
    out: Dict[str, Any] = {
        "model": bp.name,
        "run_id": meta.get("run_id", eff_run_id),
        "stage_id": meta.get("stage_id", stage_id),
        "step": last_step,
        "hidden_size": final_h,
        "n_layers": final_l,
        "n_heads": final_heads,
        "final_val_loss": meta.get("final_val_loss"),
        "chunks_processed": len(chunks),
        "weights": str(weights_path),
        "tokenizer": str(tok_path),
        "quantized": q_info,
    }
    if export_evrbin:
        export_model(
            weights_path, tok_path, evrbin_path, final_h, state_size, final_l, final_heads,
            force=True, quantize=quantize_evrbin,
        )
        out["evrbin"] = str(evrbin_path)
        out["evrbin_bytes"] = evrbin_path.stat().st_size
        out["evrbin_quantize"] = quantize_evrbin
    return out


def run_growth_schedule(
    bp: ModelBlueprint,
    corpus_path: Path,
    work_dir: Path,
    *,
    start_stage: int = 1,
    end_stage: int = 2,
    stages: Optional[Sequence[Dict[str, int]]] = None,
    max_loss_increase: float = 0.25,
    **stage_kwargs: Any,
) -> Dict[str, Any]:
    """Execute multi-stage progressive growth (width + depth) with checkpoint backup and rollback on gate failure."""
    schedule = list(stages or GROWTH_STAGES)
    if not 1 <= start_stage <= end_stage <= len(schedule):
        raise ValueError(f"invalid stage range {start_stage}..{end_stage} for {len(schedule)} stages")
    work_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    weights_path = work_dir / f"{bp.name}.npz"
    companions = [weights_path, weights_path.with_suffix(".meta.json"), weights_path.with_suffix(".opt.npz")]
    backup_dir = work_dir / ".rollback_backup"
    stage_results: List[Dict[str, Any]] = []

    for s_idx in range(start_stage - 1, end_stage):
        spec = schedule[s_idx]
        meta_file = weights_path.with_suffix(".meta.json")
        prev_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
        prev_h = int(prev_meta.get("hidden_size", spec["hidden_size"]))
        expand_factor = (spec["hidden_size"] / prev_h) if weights_path.is_file() and spec["hidden_size"] > prev_h else 1.0

        if weights_path.is_file():
            backup_dir.mkdir(parents=True, exist_ok=True)
            for src in companions:
                if src.is_file():
                    shutil.copy2(src, backup_dir / src.name)

        stage_opts = dict(stage_kwargs)
        if spec["stage"] >= 4:
            stage_opts.setdefault("dtype", "bf16")
            stage_opts.setdefault("memory_budget_gb", 30.0 if spec["stage"] == 4 else 31.0)
            stage_opts.setdefault("train_last_layers", 4 if spec["stage"] == 4 else 1)
        if spec["stage"] == 5:
            stage_opts.setdefault("batch_size", 1)
            stage_opts.setdefault("block_size", 8)
        if s_idx == end_stage - 1 and end_stage >= 4:
            stage_opts.setdefault("quantize_evrbin", "int8")
        try:
            res = run_progressive_stage(
                bp,
                corpus_path,
                work_dir,
                hidden_size=prev_h if weights_path.is_file() else spec["hidden_size"],
                n_layers=int(prev_meta.get("n_layers", spec["n_layers"])) if weights_path.is_file() else spec["n_layers"],
                n_heads=int(prev_meta.get("n_heads", spec["n_heads"])) if weights_path.is_file() else spec["n_heads"],
                target_layers=spec["n_layers"],
                expand_factor=expand_factor,
                max_loss_increase=max_loss_increase if weights_path.is_file() else None,
                run_id=run_id,
                stage_id=f"stage-{spec['stage']}",
                export_evrbin=(s_idx == end_stage - 1),
                # The last chunk is the one that exports: adopting full-width RMSNorm there is
                # what makes the trained function match what libevr computes.
                reset_norm_width=(s_idx == end_stage - 1),
                **stage_opts,
            )
            stage_results.append(res)
        except Exception as exc:
            if backup_dir.is_dir():
                for src in companions:
                    bkp = backup_dir / src.name
                    if bkp.is_file():
                        shutil.copy2(bkp, src)
            # Not every failure is the gate: an OOM or a missing corpus file must
            # not be reported as a validation regression, or the operator will
            # change the data strategy for the wrong reason.
            raise RuntimeError(f"stage-{spec['stage']} failed and rolled back: {exc}") from exc

    return {
        "run_id": run_id,
        "model": bp.name,
        "stages": stage_results,
        "evrbin": stage_results[-1].get("evrbin"),
        "quantized": stage_results[-1].get("quantized"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("plan", help="Show English-only parameter reallocation and 10-15GB target specs for Model A & B")

    tahoe_p = sub.add_parser("tahoe", help="Collect macOS Tahoe system knowledge corpus")
    tahoe_p.add_argument("--output", type=Path, default=Path("evr/corpus.tahoe.jsonl"))

    dist_p = sub.add_parser("distill", help="Distill training examples from teacher endpoints")
    dist_p.add_argument("--source", action="append", type=Path, required=True)
    dist_p.add_argument("--output", type=Path, default=Path("evr/corpus.distilled.jsonl"))
    dist_p.add_argument("--base-url", default="http://localhost:8080/v1")
    dist_p.add_argument("--model", required=True)
    dist_p.add_argument("--token", default="")
    dist_p.add_argument("--max-examples", type=int, default=50)

    train_p = sub.add_parser("train", help="Run disk-chunked progressive training + SCALE expansion + .evrbin export")
    train_p.add_argument("--blueprint", choices=tuple(BLUEPRINTS), required=True)
    train_p.add_argument("--corpus", type=Path, required=True)
    train_p.add_argument("--work-dir", type=Path, default=Path("evr/progressive_runs"))
    train_p.add_argument("--vocab-size", type=int, default=None)
    train_p.add_argument("--hidden-size", type=int, default=None)
    train_p.add_argument("--n-layers", type=int, default=None)
    train_p.add_argument("--n-heads", type=int, default=None)
    train_p.add_argument("--max-steps-per-chunk", type=int, default=10)
    train_p.add_argument("--expand-factor", type=float, default=1.0)

    grow_p = sub.add_parser("grow", help="Run multi-stage width+depth growth schedule with validation gate and rollback")
    grow_p.add_argument("--blueprint", choices=tuple(BLUEPRINTS), required=True)
    grow_p.add_argument("--corpus", type=Path, required=True)
    grow_p.add_argument("--work-dir", type=Path, default=Path("evr/progressive_runs"))
    grow_p.add_argument("--start-stage", type=int, default=1)
    grow_p.add_argument("--end-stage", type=int, default=2)
    grow_p.add_argument("--max-steps-per-chunk", type=int, default=10)
    grow_p.add_argument("--learning-rate", type=float, default=1e-4)
    grow_p.add_argument("--max-loss-increase", type=float, default=0.25)
    grow_p.add_argument("--strict-vocab", action="store_true", help="Fail early if trained tokenizer misses blueprint vocab_size")

    args = parser.parse_args()
    if args.cmd == "plan":
        print(json.dumps([reallocation_report(MODEL_A_CHAT), reallocation_report(MODEL_B_CODE)], indent=2))
        return 0
    if args.cmd == "tahoe":
        n = collect_tahoe_corpus(args.output)
        print(json.dumps({"output": str(args.output), "records": n}, indent=2))
        return 0
    if args.cmd == "distill":
        n = distill_from_teachers(
            args.source,
            args.output,
            [{"base_url": args.base_url, "model": args.model, "token": args.token}],
            max_examples=args.max_examples,
        )
        print(json.dumps({"output": str(args.output), "written": n}, indent=2))
        return 0
    if args.cmd == "train":
        res = run_progressive_stage(
            BLUEPRINTS[args.blueprint],
            args.corpus,
            args.work_dir / args.blueprint,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            max_steps_per_chunk=args.max_steps_per_chunk,
            expand_factor=args.expand_factor,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "grow":
        res = run_growth_schedule(
            BLUEPRINTS[args.blueprint],
            args.corpus,
            args.work_dir / args.blueprint,
            start_stage=args.start_stage,
            end_stage=args.end_stage,
            max_steps_per_chunk=args.max_steps_per_chunk,
            learning_rate=args.learning_rate,
            max_loss_increase=args.max_loss_increase,
            strict_vocab=args.strict_vocab,
        )
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
