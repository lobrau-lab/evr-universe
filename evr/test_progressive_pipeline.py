#!/usr/bin/env python3
"""End-to-end tests for progressive_pipeline.py (reallocation, Tahoe corpus, distillation, chunking, quantization, .evrbin export)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from evr.export_evrbin import load_evrbin
from evr.progressive_pipeline import (
    MODEL_A_CHAT,
    MODEL_B_CODE,
    _chunk_corpus_files,
    collect_tahoe_corpus,
    distill_from_teachers,
    quantize_npz_int8,
    reallocation_report,
    run_progressive_stage,
)
from evr.tokenizer import ByteBPETokenizer
from evr.train import MLX_AVAILABLE


class ProgressivePipelineTests(unittest.TestCase):
    def test_reallocation_reports_target_weight_class(self):
        rep_a = reallocation_report(MODEL_A_CHAT)
        rep_b = reallocation_report(MODEL_B_CODE)
        self.assertEqual(rep_a["vocab_size"], 24576)
        self.assertEqual(rep_b["vocab_size"], 32768)
        self.assertGreater(rep_a["freed_vocab_parameters"], rep_b["freed_vocab_parameters"])
        self.assertGreaterEqual(rep_a["estimated_int8_gb"], 10.0)
        self.assertLessEqual(rep_a["estimated_int8_gb"], 15.0)
        self.assertGreaterEqual(rep_b["estimated_int8_gb"], 10.0)
        self.assertLessEqual(rep_b["estimated_int8_gb"], 15.0)

    def test_tahoe_corpus_and_teacher_distillation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tahoe_file = tmp_path / "tahoe.jsonl"
            n = collect_tahoe_corpus(tahoe_file)
            self.assertGreaterEqual(n, 10)

            src_doc = tmp_path / "src.txt"
            src_doc.write_text("Swift 6 and Apple Metal power local inference on macOS Tahoe.", encoding="utf-8")
            distilled_file = tmp_path / "distilled.jsonl"
            canned = json.dumps({
                "question": "What powers local inference on macOS Tahoe?",
                "answer": "Swift 6 and Apple Metal.",
                "verify": "PASS",
                "route": "code",
            })
            with mock.patch("evr.progressive_pipeline.TeacherClient.complete", return_value=canned):
                wrote = distill_from_teachers(
                    [src_doc],
                    distilled_file,
                    [{"base_url": "http://localhost:8080/v1", "model": "mock-teacher"}],
                    max_examples=5,
                )
            self.assertEqual(wrote, 1)
            self.assertIn("Apple Metal", distilled_file.read_text(encoding="utf-8"))
            record = json.loads(distilled_file.read_text(encoding="utf-8").strip())
            self.assertEqual(record["route"], "code")
            self.assertEqual(record["teacher_model"], "mock-teacher")
            self.assertTrue(record["provenance_hash"])
            self.assertIn("human_review_required", record["verification"])

    def test_chunking_quantization_and_evrbin_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus = tmp_path / "train.jsonl"
            n_tahoe = collect_tahoe_corpus(corpus)
            self.assertGreaterEqual(n_tahoe, 10)
            extra = [
                json.dumps({"text": f"<|sys|>English coding.<|eom|><|usr|>Explain loop {i}.<|eom|><|evr|>Iterate cleanly in Python and Swift.<|verify|>PASS<|eom|>"})
                for i in range(12)
            ]
            corpus.write_text(corpus.read_text(encoding="utf-8") + "\n".join(extra) + "\n", encoding="utf-8")

            work = tmp_path / "work"
            chunks = _chunk_corpus_files(corpus, work / "chunks", lines_per_chunk=11)
            self.assertEqual(len(chunks), 3)

            if MLX_AVAILABLE:
                res = run_progressive_stage(
                    MODEL_B_CODE,
                    corpus,
                    work,
                    vocab_size=320,
                    hidden_size=32,
                    n_layers=2,
                    n_heads=4,
                    block_size=16,
                    batch_size=2,
                    grad_accum=1,
                    tbptt_chunk=8,
                    max_steps_per_chunk=2,
                    expand_factor=1.0,
                    lines_per_chunk=11,
                    dtype="bf16",
                    export_evrbin=True,
                )
                self.assertEqual(res["chunks_processed"], 3)
                self.assertGreater(res["evrbin_bytes"], 0)
                self.assertLess(res["quantized"]["int8_bytes"], res["quantized"]["fp32_bytes"])
                loaded = load_evrbin(res["evrbin"])
                self.assertEqual(loaded["header"]["hidden_size"], 32)
                self.assertEqual(loaded["header"]["num_layers"], 2)
            else:
                # Headless sandbox fallback: verify quantization + .evrbin export + load_evrbin without Metal GPU
                w_path = work / f"{MODEL_B_CODE.name}.npz"
                t_path = work / f"{MODEL_B_CODE.name}.tokenizer.json"
                q_path = work / f"{MODEL_B_CODE.name}.int8.npz"
                rng = np.random.default_rng(7)
                tok = ByteBPETokenizer().train(["Swift 6 and Apple Metal on macOS Tahoe."], vocab_size=320)
                vocab_size = tok.vocab_size
                tok.save(t_path)
                np.savez(
                    w_path,
                    **{
                        "embedding.weight": rng.normal(0, 0.02, (vocab_size, 32)).astype(np.float32),
                        "layers.0.mlp_gate.weight": rng.normal(0, 0.02, (64, 32)).astype(np.float32),
                        "lm_head.weight": rng.normal(0, 0.02, (vocab_size, 32)).astype(np.float32),
                    },
                )
                q_info = quantize_npz_int8(w_path, q_path)
                self.assertLess(q_info["int8_bytes"], q_info["fp32_bytes"])
                from evr.export_evrbin import export_model
                evrbin_path = work / f"{MODEL_B_CODE.name}.evrbin"
                export_model(w_path, t_path, evrbin_path, 32, 2 * 4 * 8 * 8, 2, 4, force=True)
                loaded = load_evrbin(evrbin_path)
                self.assertEqual(loaded["header"]["hidden_size"], 32)
                self.assertEqual(loaded["header"]["num_layers"], 2)
                self.assertEqual(q_info["format"], "archival_int8_only")
                self.assertFalse(q_info["runtime_loadable"])

    def test_int8_quantization_keeps_small_weight_rows(self):
        # A float16 scale underflows to zero for rows this small, and the whole
        # row used to archive as zeros instead of its true (tiny) values.
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "weights.npz"
            archive = Path(work) / "int8.npz"
            tiny = np.array([[1e-7, -3e-7, 2e-7], [5e-8, -9e-8, 1e-9]], dtype=np.float32)
            normal = np.array([[1.0, -2.0], [0.5, 3.0]], dtype=np.float32)
            np.savez(source, **{"layers.0.query.weight": tiny, "layers.0.key.weight": normal})
            quantize_npz_int8(source, archive)
            with np.load(archive, allow_pickle=False) as saved:
                scales = saved["layers.0.query.weight.scale"]
                self.assertTrue(np.all(scales.reshape(tiny.shape[0], -1) > 0),
                                f"per-row scale underflowed to zero: {scales}")
                rebuilt = saved["layers.0.query.weight"].astype(np.float32) * scales
                self.assertTrue(np.abs(rebuilt).max() > 0, "small weight row archived as zeros")
                self.assertLess(float(np.abs(rebuilt - tiny).max()), 1e-8)
                rebuilt_normal = saved["layers.0.key.weight"].astype(np.float32) * saved["layers.0.key.weight.scale"]
                self.assertLess(float(np.abs(rebuilt_normal - normal).max()), 0.02)

    def test_control_token_stripping_and_provenance_and_rollback(self):
        from evr.chat import clean_generated_text, stop_token_ids
        from evr.progressive_pipeline import run_growth_schedule

        tok = ByteBPETokenizer().train(["hello world"], vocab_size=262)
        stops = stop_token_ids(tok)
        self.assertIsInstance(stops, set)
        self.assertEqual(clean_generated_text("Answer is 42.<|verify|>PASS<|eom|>junk"), "Answer is 42.")
        self.assertEqual(clean_generated_text("<|evr|>Hello<|usr|>next"), "Hello")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tahoe_file = tmp_path / "tahoe.jsonl"
            collect_tahoe_corpus(tahoe_file)
            rows = [json.loads(line) for line in tahoe_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            provs = {r.get("provenance") for r in rows}
            self.assertIn("synthetic_seed", provs)
            self.assertIn("local_platform_probe", provs)

            work = tmp_path / "rollback"
            work.mkdir()
            w = work / f"{MODEL_B_CODE.name}.npz"
            w.write_bytes(b"ORIGINAL_WEIGHTS")
            stages = (
                {"stage": 1, "hidden_size": 32, "n_layers": 2, "n_heads": 4},
                {"stage": 2, "hidden_size": 48, "n_layers": 3, "n_heads": 6},
            )
            with mock.patch("evr.progressive_pipeline.evr_train", side_effect=RuntimeError("gate failed")):
                with self.assertRaises(RuntimeError):
                    run_growth_schedule(MODEL_B_CODE, tahoe_file, work, start_stage=2, end_stage=2, stages=stages)
            self.assertEqual(w.read_bytes(), b"ORIGINAL_WEIGHTS")

    def test_provider_discovery_edge_cases(self):
        from server.adapters.discover_providers import sync_models

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_file = tmp_path / "providers.json"
            models_dir = tmp_path / "models"
            dup_evr = [
                {"id": "evr/demo", "path": tmp_path / "a.evrbin"},
                {"id": "evr/demo", "path": tmp_path / "b.evrbin"},
            ]
            with mock.patch("server.adapters.discover_providers.collect_evr_models", return_value=dup_evr), \
                 mock.patch("server.adapters.discover_providers.collect_hf_and_mlx_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_gguf_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_ollama_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_live_http_models", return_value=[]):
                res = sync_models(models_dir, out_file, python_bin="python3")
            self.assertTrue(out_file.is_file())
            self.assertEqual(res["evr_models_registered"], ["evr/demo", "evr/demo"])
            data = json.loads(out_file.read_text(encoding="utf-8"))
            evr_ids = [p["id"] for p in data["providers"] if p["id"] == "evr/demo"]
            self.assertEqual(len(evr_ids), 1)

    def test_auto_router_replaces_duplicate_evr_residents(self):
        from server.adapters.discover_providers import sync_models

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "models"
            models_dir.mkdir()
            chat = models_dir / "evr-model-a-chat.evrbin"
            code = models_dir / "evr-model-b-code.evrbin"
            chat.write_bytes(b"x")
            code.write_bytes(b"x")
            (models_dir / "evr-router.npz").write_bytes(b"x")
            found = [
                {"id": "evr/evr-model-a-chat", "path": chat},
                {"id": "evr/evr-model-b-code", "path": code},
            ]
            with mock.patch("server.adapters.discover_providers.collect_evr_models", return_value=found), \
                 mock.patch("server.adapters.discover_providers.collect_hf_and_mlx_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_gguf_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_ollama_models", return_value=[]), \
                 mock.patch("server.adapters.discover_providers.collect_live_http_models", return_value=[]):
                sync_models(models_dir, tmp_path / "providers.json", python_bin="python3")
            data = json.loads((tmp_path / "providers.json").read_text(encoding="utf-8"))
            ids = [p["id"] for p in data["providers"]]
            self.assertEqual([i for i in ids if i.startswith("evr/")], ["evr/auto"])
            auto = next(p for p in data["providers"] if p["id"] == "evr/auto")
            self.assertTrue(auto["persistent"])
            self.assertGreater(auto["memory_mb"], 0)

    def test_int8_evrbin_export_and_native_kernel(self):
        import subprocess
        from evr.export_evrbin import export_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            w_path = tmp_path / "model.npz"
            t_path = tmp_path / "tokenizer.json"
            fp32_bin = tmp_path / "model_fp32.evrbin"
            i8_bin = tmp_path / "model_i8.evrbin"

            tok = ByteBPETokenizer().train(["Swift 6 and Apple Metal on macOS Tahoe."], vocab_size=262)
            tok.save(t_path)
            rng = np.random.default_rng(7)
            h, ffn, v = 16, 32, tok.vocab_size
            arrays = {
                "embedding.weight": rng.normal(0, 0.05, (v, h)).astype(np.float32),
                "lm_head.weight": rng.normal(0, 0.05, (v, h)).astype(np.float32),
                "lm_head.bias": np.zeros((v,), dtype=np.float32),
            }
            for name in ("query", "key", "value", "write_gate", "time_constant", "write_rate", "output"):
                arrays[f"layers.0.{name}.weight"] = rng.normal(0, 0.05, (h, h)).astype(np.float32)
                arrays[f"layers.0.{name}.bias"] = np.zeros((h,), dtype=np.float32)
            arrays["layers.0.mlp_gate.weight"] = rng.normal(0, 0.05, (ffn, h)).astype(np.float32)
            arrays["layers.0.mlp_up.weight"] = rng.normal(0, 0.05, (ffn, h)).astype(np.float32)
            arrays["layers.0.mlp_down.weight"] = rng.normal(0, 0.05, (h, ffn)).astype(np.float32)
            np.savez(w_path, **arrays)

            export_model(w_path, t_path, fp32_bin, h, 1 * 2 * 8 * 8, 1, 2, force=True, quantize="fp32")
            export_model(w_path, t_path, i8_bin, h, 1 * 2 * 8 * 8, 1, 2, force=True, quantize="int8")
            self.assertLess(i8_bin.stat().st_size, fp32_bin.stat().st_size)

            loaded = load_evrbin(i8_bin)
            self.assertEqual(loaded["tensors"]["layers.0.query.weight"].dtype, np.int8)
            self.assertEqual(loaded["tensors"]["layers.0.query.s"].dtype, np.float32)

            test_kernel = Path(__file__).resolve().parent / "test_kernel"
            if test_kernel.is_file():
                proc = subprocess.run([str(test_kernel), str(i8_bin)], capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
