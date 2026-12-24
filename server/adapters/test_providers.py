#!/usr/bin/env python3
"""Unit tests for discover_providers.py and gguf_provider.py."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discover_providers  # noqa: E402
import gguf_provider  # noqa: E402


class DiscoverProvidersTests(unittest.TestCase):
    def test_collect_ollama_preserves_canonical_model_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifests = root / ".ollama" / "models" / "manifests" / "registry.ollama.ai" / "library" / "gpt-oss"
            blobs = root / ".ollama" / "models" / "blobs"
            manifests.mkdir(parents=True)
            blobs.mkdir(parents=True)
            digest = "sha256:" + "a" * 64
            (blobs / digest.replace(":", "-")).write_bytes(b"GGUF")
            (manifests / "20b").write_text(
                '{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"%s"}]}' % digest,
                encoding="utf-8",
            )
            models_dir = root / "models"
            with mock.patch.object(Path, "home", return_value=root):
                found = discover_providers.collect_ollama_models(models_dir, mode="symlink")
            self.assertEqual([item["id"] for item in found], ["ollama/gpt-oss:20b"])
            self.assertTrue((models_dir / "ollama--gpt-oss-20b" / "model.gguf").exists())

    def test_prune_broken_links_removes_dangling_and_empty_wrappers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            # Dangling top-level symlink
            dead_top = models_dir / "mlx-community--dead"
            os.symlink("/nonexistent/path/model", dead_top)

            # Empty wrapper dir after dangling child symlink is removed
            ollama_dir = models_dir / "ollama--old"
            ollama_dir.mkdir()
            os.symlink("/nonexistent/blob", ollama_dir / "model.gguf")

            # Valid file should survive
            valid_dir = models_dir / "llamacpp--good"
            valid_dir.mkdir()
            valid_file = valid_dir / "good.gguf"
            valid_file.write_bytes(b"GGUF")

            removed = discover_providers.prune_broken_links(models_dir)
            self.assertFalse(dead_top.is_symlink())
            self.assertFalse(ollama_dir.exists())
            self.assertTrue(valid_file.is_file())
            self.assertGreaterEqual(len(removed), 3)

    def test_collect_hf_and_mlx_discovers_two_level_owner_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            omlx_root = root / "omlx"
            good_repo = omlx_root / "lmstudio-community" / "gemma-4-E4B-it-MLX-4bit"
            good_repo.mkdir(parents=True)
            (good_repo / "config.json").write_text("{}", encoding="utf-8")
            (good_repo / "tokenizer.json").write_text("{}", encoding="utf-8")
            (good_repo / "model.safetensors").write_bytes(b"weights")

            # Incomplete repo (missing tokenizer) must be ignored
            bad_repo = omlx_root / "org" / "gemma-4-broken-mlx"
            bad_repo.mkdir(parents=True)
            (bad_repo / "config.json").write_text("{}", encoding="utf-8")
            (bad_repo / "model.safetensors").write_bytes(b"weights")

            with mock.patch.object(Path, "home", return_value=root):
                (root / ".omlx").mkdir()
                os.symlink(str(omlx_root), str(root / ".omlx" / "models"))
                found = discover_providers.collect_hf_and_mlx_models(models_dir, mode="symlink")

            ids = [m["id"] for m in found]
            self.assertEqual(ids, ["lmstudio-community/gemma-4-E4B-it-MLX-4bit"])
            link = models_dir / "lmstudio-community--gemma-4-E4B-it-MLX-4bit"
            self.assertTrue(link.is_symlink() and link.exists())


class GGUFProviderTests(unittest.TestCase):
    def test_gemma_template_and_stop_token(self) -> None:
        msgs = [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
        ]
        prompt, stop = gguf_provider._format_prompt_for_model("gemma-3-12b-it-qat-Q4_0.gguf", msgs)
        self.assertEqual(stop, "<end_of_turn>")
        self.assertIn("<start_of_turn>user\nBe terse.\n\nHi<end_of_turn>", prompt)
        self.assertTrue(prompt.endswith("<start_of_turn>model\n"))

    def test_chatml_template_and_clean_output(self) -> None:
        msgs = [{"role": "user", "content": "Hi"}]
        prompt, stop = gguf_provider._format_prompt_for_model("Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", msgs)
        self.assertEqual(stop, "<|im_end|>")
        self.assertIn("<|im_start|>user\nHi<|im_end|>", prompt)
        self.assertEqual(gguf_provider._clean_output("OK. [end of text]"), "OK.")
        self.assertEqual(gguf_provider._clean_output("<think>hmm</think>Answer<end_of_turn>extra"), "Answer")

    def test_gpt_oss_harmony_preamble_is_reduced_to_spark_decision(self) -> None:
        raw = (
            'We need to output JSON. '
            '{"action":"call_tool","payload":{"name":"write_file",'
            '"arguments":{"path":"approval_positive.txt",'
            '"content":"APPROVAL_POSITIVE_TEST"}}}'
            '<|end|><|start|>assistant<|channel|>final_answer '
            '<|constrain|>json\n'
            '{"action":"call_tool","payload":{"name":"write_file",'
            '"arguments":{"path":"approval_positive.txt",'
            '"content":"APPROVAL_POSITIVE_TEST"}}}'
        )
        cleaned = gguf_provider._clean_output(raw)
        self.assertEqual(cleaned, '{"action":"call_tool","payload":{"name":"write_file","arguments":{"path":"approval_positive.txt","content":"APPROVAL_POSITIVE_TEST"}}}')

    def test_clean_output_selects_last_valid_decision_after_draft(self) -> None:
        raw = (
            'draft {"action":"final_answer","payload":"stale"} '
            'revision {"action":"call_tool","payload":{"name":"read_file",'
            '"arguments":{"path":"README.md"}}}'
        )
        self.assertEqual(
            gguf_provider._clean_output(raw),
            '{"action":"call_tool","payload":{"name":"read_file","arguments":{"path":"README.md"}}}',
        )

    def test_clean_output_ignores_invalid_last_candidate(self) -> None:
        raw = (
            'draft {"action":"ask_user","payload":"keep this"} '
            'broken {"action":"final_answer","payload":'
        )
        self.assertEqual(
            gguf_provider._clean_output(raw),
            '{"action":"ask_user","payload":"keep this"}',
        )


if __name__ == "__main__":
    unittest.main()
