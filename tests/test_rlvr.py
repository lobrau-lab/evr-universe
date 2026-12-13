import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evr.export_evrbin import load_evrbin
from evr.rlvr_loop import (
    append_verified_trace,
    distill_verified_traces,
    generate_candidate,
    load_verified_traces,
    run_batch,
)
from evr.tokenizer import ByteBPETokenizer
from evr.train import EVRModel, MLX_AVAILABLE, save_weights
from evr.verifier import is_safe_candidate, sandbox_available, verify_task


class VerifierTests(unittest.TestCase):
    def test_exact_math_is_machine_checked(self):
        task = {"kind": "math", "expression": "2 + 3 * 4", "expected": 14}
        self.assertEqual(verify_task(task, "14").reward, 1.0)
        self.assertEqual(verify_task(task, "15").reward, 0.0)

    def test_logic_assertions_are_evaluated_exactly(self):
        task = {"kind": "logic", "assertions": [{"left": 2, "op": "<", "right": 3}]}
        self.assertEqual(verify_task(task, "PASS").reward, 1.0)
        self.assertEqual(
            verify_task({"kind": "logic", "assertions": [{"left": 3, "op": "<", "right": 2}]}, "PASS").reward,
            0.0,
        )

    def test_json_schema_and_loopback_action_are_validated(self):
        schema = {
            "type": "object",
            "required": ["action", "osc_path"],
            "properties": {
                "action": {"const": "send_osc"},
                "osc_path": {"type": "string", "enum": ["/avatar/move"]},
            },
            "additionalProperties": False,
        }
        task = {"kind": "json", "schema": schema}
        self.assertEqual(
            verify_task(task, '{"action":"send_osc","osc_path":"/avatar/move"}').reward,
            1.0,
        )
        self.assertEqual(
            verify_task(task, '{"action":"send_osc","osc_path":"/avatar/move","host":"remote"}').reward,
            0.0,
        )
        self.assertEqual(
            verify_task(
                {"kind": "osc_action"},
                '{"action":"send_osc","osc_path":"/avatar/parameters/test","args":["ok",1]}',
            ).reward,
            1.0,
        )
        self.assertEqual(
            verify_task(
                {"kind": "osc_action"},
                '{"action":"send_osc","osc_path":"/avatar/parameters/test","args":[],"host":"remote"}',
            ).reward,
            0.0,
        )

    @unittest.skipUnless(sandbox_available(), "macOS sandbox execution unavailable")
    def test_python_tests_run_in_the_sandbox(self):
        task = {
            "kind": "python_test",
            "target": "answer.py",
            "tests": {"test_answer.py": "import unittest\nfrom answer import add\nclass T(unittest.TestCase):\n def test_add(self): self.assertEqual(add(2, 3), 5)\n"},
        }
        self.assertEqual(verify_task(task, "def add(a, b): return a + b\n").reward, 1.0)
        self.assertEqual(verify_task(task, "def add(a, b): return a - b\n").reward, 0.0)
        duplicate_target = {
            **task,
            "tests": {
                **task["tests"],
                "answer.py": "def add(a, b): return a + b\n",
            },
        }
        self.assertEqual(verify_task(duplicate_target, "not valid python").reward, 0.0)

    @unittest.skipUnless(sandbox_available(), "macOS sandbox execution unavailable")
    def test_sandbox_blocks_home_reads_and_network(self):
        task = {
            "kind": "python_test",
            "target": "answer.py",
            "tests": {
                "test_answer.py": (
                    "import os, socket, unittest\n"
                    "class T(unittest.TestCase):\n"
                    " def test_denied(self):\n"
                    "  with self.assertRaises(PermissionError): os.listdir('/Users')\n"
                    "  s=socket.socket()\n"
                    "  with self.assertRaises(OSError): s.connect(('127.0.0.1', 9))\n"
                )
            },
        }
        self.assertEqual(verify_task(task, "# candidate module\n").reward, 1.0)

    @unittest.skipUnless(sandbox_available(), "macOS sandbox execution unavailable")
    def test_sandbox_timeout_fails_closed(self):
        task = {
            "kind": "python_test",
            "target": "answer.py",
            "tests": {"test_answer.py": "while True: pass\n"},
        }
        self.assertEqual(verify_task(task, "# candidate module\n").reward, 0.0)

    @unittest.skipUnless(shutil.which("go") and sandbox_available(), "Go toolchain or macOS sandbox unavailable")
    def test_go_tests_run_in_the_sandbox(self):
        task = {
            "kind": "go_test",
            "target": "answer.go",
            "tests": {"answer_test.go": "package answer\nimport \"testing\"\nfunc TestAdd(t *testing.T) { if Add(2, 3) != 5 { t.Fatal(\"bad\") } }\n"},
        }
        source = "package answer\nfunc Add(a, b int) int { return a + b }\n"
        self.assertEqual(verify_task(task, source).reward, 1.0)
        self.assertEqual(verify_task(task, source.replace("a + b", "a - b")).reward, 0.0)

    def test_secret_filter_rejects_traces_before_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.jsonl"
            task = {"kind": "exact", "expected": "ok", "prompt": "say ok"}
            self.assertFalse(is_safe_candidate("api_key='this-is-a-test-secret-value'"))
            self.assertFalse(append_verified_trace(path, task, "api_key='this-is-a-test-secret-value'"))
            self.assertFalse(path.exists())
            self.assertTrue(append_verified_trace(path, task, "ok"))
            self.assertFalse(append_verified_trace(path, task, "wrong"))
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["reward"], 1.0)

    def test_batch_appends_passing_candidates_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.jsonl"
            tasks = [
                {"kind": "math", "expression": "1 + 1", "expected": 2, "prompt": "Compute 1+1"},
                {"kind": "math", "expression": "2 + 2", "expected": 4, "prompt": "Compute 2+2"},
            ]
            summary = run_batch(tasks, lambda prompt: "2" if "1+1" in prompt else "3", path)
            self.assertEqual(summary, {"passed": 1, "rejected": 1, "generator_errors": 0})
            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_generator_crash_is_not_counted_as_a_rejected_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.jsonl"
            path.touch()
            tasks = [{"kind": "math", "expression": "1 + 1", "expected": 2, "prompt": "Compute 1+1"}]

            def broken(prompt):
                raise ValueError("Expected shape (32, 8) but received shape (64, 8)")

            with contextlib.redirect_stderr(io.StringIO()) as captured:
                summary = run_batch(tasks, broken, path)
            self.assertEqual(summary, {"passed": 0, "rejected": 0, "generator_errors": 1})
            self.assertIn("Expected shape", captured.getvalue())

    def test_trace_loader_rechecks_the_verifier_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.jsonl"
            task = {"kind": "exact", "expected": "ok", "prompt": "say ok"}
            self.assertTrue(append_verified_trace(path, task, "ok"))
            record = json.loads(path.read_text())
            record["candidate"] = "wrong"
            record["text"] = "<|usr|>say ok<|eom|><|evr|>wrong<|verify|>PASS<|eom|>"
            path.write_text(json.dumps(record) + "\n")
            self.assertEqual(load_verified_traces(path), [])

    def test_writer_refuses_to_append_to_a_tainted_trace_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.jsonl"
            path.write_text("api_key='this-is-a-test-secret-value'\n")
            task = {"kind": "exact", "expected": "ok", "prompt": "say ok"}
            self.assertFalse(append_verified_trace(path, task, "ok"))
            self.assertIn("api_key", path.read_text())


@unittest.skipUnless(MLX_AVAILABLE, "MLX/Metal unavailable")
class EVRBinRoundTripTests(unittest.TestCase):
    def test_exported_tensors_load_back_exactly(self):
        from evr.export_evrbin import export_model

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            ByteBPETokenizer().train(["the same text", "the same text"], vocab_size=270).save(tokenizer_path)
            weights_path = root / "weights.npz"
            expected = np.arange(16, dtype=np.float32).reshape(4, 4)
            np.savez(weights_path, projection=expected)
            output = root / "model.evrbin"
            export_model(weights_path, tokenizer_path, output, hidden_size=4, state_size=16)
            loaded = load_evrbin(output)
            np.testing.assert_array_equal(loaded["tensors"]["projection"], expected)

    def test_greedy_generation_and_verified_distillation_round_trip(self):
        from evr.rlvr_loop import load_manifest
        from evr.export_evrbin import export_model

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            tokenizer = ByteBPETokenizer().train(["hello hello"], vocab_size=270)
            tokenizer.save(tokenizer_path)
            weights_path = root / "model.npz"
            hidden, layers, heads = 8, 2, 2
            save_weights(EVRModel(tokenizer.vocab_size, hidden, layers, heads), weights_path)
            output = root / "model.evrbin"
            state_size = layers * heads * (hidden // heads) ** 2
            export_model(
                weights_path, tokenizer_path, output, hidden_size=hidden,
                state_size=state_size, num_layers=layers, num_heads=heads,
            )
            self.assertIsInstance(generate_candidate(
                weights_path, tokenizer_path, "hello", max_tokens=2, model_path=output
            ), str)

            traces = root / "verified.jsonl"
            task = {"kind": "exact", "expected": "ok", "prompt": "say ok"}
            self.assertTrue(append_verified_trace(traces, task, "ok"))
            manifest = load_manifest()
            self.assertTrue(distill_verified_traces(
                traces, weights_path, tokenizer_path, output,
                seed=manifest["seed"], max_steps=1, max_loss_increase=100.0,
            ))
            self.assertIn("lm_head.weight", load_evrbin(output)["tensors"])

    def test_loss_regression_restores_checkpoint_and_export(self):
        from evr.export_evrbin import export_model

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            tokenizer = ByteBPETokenizer().train(["hello hello"], vocab_size=270)
            tokenizer.save(tokenizer_path)
            weights_path = root / "model.npz"
            hidden, layers, heads = 8, 2, 2
            save_weights(EVRModel(tokenizer.vocab_size, hidden, layers, heads), weights_path)
            traces = root / "verified.jsonl"
            self.assertTrue(append_verified_trace(
                traces, {"kind": "exact", "expected": "ok", "prompt": "say ok"}, "ok"
            ))
            output = root / "model.evrbin"
            state_size = layers * heads * (hidden // heads) ** 2
            export_model(
                weights_path, tokenizer_path, output, hidden_size=hidden,
                state_size=state_size, num_layers=layers, num_heads=heads,
            )
            checkpoint_before = weights_path.read_bytes()
            export_before = output.read_bytes()
            with patch("evr.train.evaluate", side_effect=[1.0, 2.0]):
                self.assertFalse(distill_verified_traces(
                    traces, weights_path, tokenizer_path, output,
                    max_steps=1, max_loss_increase=0.0,
                ))
            self.assertEqual(weights_path.read_bytes(), checkpoint_before)
            self.assertEqual(output.read_bytes(), export_before)


if __name__ == "__main__":
    unittest.main()
