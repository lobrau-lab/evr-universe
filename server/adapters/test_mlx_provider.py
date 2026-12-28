#!/usr/bin/env python3
"""Unit tests for KV prompt-cache reuse and prefix stability in mlx_provider.py."""
from __future__ import annotations

import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx_provider  # noqa: E402


class _FakeGenResult:
    def __init__(self, text: str, prompt_tokens: int, generation_tokens: int, cached_tokens: int):
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.generation_tokens = generation_tokens
        self.cached_tokens = cached_tokens


class _FakePromptCacheState:
    def __init__(self):
        self.last_prompt = ""
        self.calls = 0


class MLXProviderPromptCacheTests(unittest.TestCase):
    def test_inject_tools_is_key_order_independent(self):
        msgs = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hi"}]
        t1 = [{"type": "function", "function": {"name": "a", "description": "desc"}}]
        t2 = [{"function": {"description": "desc", "name": "a"}, "type": "function"}]
        out1 = mlx_provider._inject_tools(msgs, t1)
        out2 = mlx_provider._inject_tools(msgs, t2)
        self.assertEqual(out1[0]["content"], out2[0]["content"])

    def test_vlm_reuses_prompt_cache_state_and_passes_enable_thinking_false(self):
        seen_enable_thinking = []
        seen_states = []

        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_prompt_utils = types.ModuleType("mlx_vlm.prompt_utils")
        fake_generate_mod = types.ModuleType("mlx_vlm.generate")
        fake_generate_mod.PromptCacheState = _FakePromptCacheState

        def fake_apply_chat_template(processor, config, messages, num_images=0, enable_thinking=True):
            seen_enable_thinking.append(enable_thinking)
            return "\n".join(f"{m['role']}:{m['content']}" for m in messages)

        def fake_generate(model, processor, prompt, max_tokens=128, temperature=0.2, verbose=False, prompt_cache_state=None):
            seen_states.append(prompt_cache_state)
            cached = 0
            if prompt_cache_state is not None:
                prompt_cache_state.calls += 1
                if prompt_cache_state.last_prompt and prompt.startswith(prompt_cache_state.last_prompt):
                    cached = len(prompt_cache_state.last_prompt)
                prompt_cache_state.last_prompt = prompt
            return _FakeGenResult("hello world", prompt_tokens=len(prompt), generation_tokens=2, cached_tokens=cached)

        fake_mlx_vlm.generate = fake_generate
        fake_prompt_utils.apply_chat_template = fake_apply_chat_template

        fake_model = types.SimpleNamespace(config={"model_type": "qwen3_5"})
        loaded = mlx_provider._LoadedModel(
            kind="vlm",
            model=fake_model,
            tok=object(),
            vlm_cache_state=_FakePromptCacheState(),
        )

        with mock.patch.dict(
            sys.modules,
            {
                "mlx_vlm": fake_mlx_vlm,
                "mlx_vlm.prompt_utils": fake_prompt_utils,
                "mlx_vlm.generate": fake_generate_mod,
            },
        ), mock.patch.dict(os.environ, {"EVR_MLX_PROMPT_CACHE": "1"}):
            r1 = mlx_provider._respond(
                loaded,
                {"operation": "chat", "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "turn1"}]},
                default_max_tokens=64,
            )
            r2 = mlx_provider._respond(
                loaded,
                {
                    "operation": "chat",
                    "messages": [
                        {"role": "system", "content": "SYS"},
                        {"role": "user", "content": "turn1"},
                        {"role": "assistant", "content": "hello world"},
                        {"role": "user", "content": "turn2"},
                    ],
                },
                default_max_tokens=64,
            )

        self.assertEqual(seen_enable_thinking, [False, False])
        self.assertIs(seen_states[0], seen_states[1])
        self.assertNotIn("cached_tokens", r1)
        self.assertGreater(r2.get("cached_tokens", 0), 0)
        self.assertEqual(r2["completion_tokens"], 2)

    def test_vlm_resets_cache_and_retries_on_warm_cache_error(self):
        attempts = {"count": 0}
        fake_mlx_vlm = types.ModuleType("mlx_vlm")
        fake_prompt_utils = types.ModuleType("mlx_vlm.prompt_utils")
        fake_generate_mod = types.ModuleType("mlx_vlm.generate")
        fake_generate_mod.PromptCacheState = _FakePromptCacheState

        def fake_apply_chat_template(processor, config, messages, num_images=0, enable_thinking=True):
            return messages[-1]["content"]

        def fake_generate(model, processor, prompt, max_tokens=128, temperature=0.2, verbose=False, prompt_cache_state=None):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("cache shape mismatch")
            return _FakeGenResult("recovered", prompt_tokens=10, generation_tokens=1, cached_tokens=0)

        fake_mlx_vlm.generate = fake_generate
        fake_prompt_utils.apply_chat_template = fake_apply_chat_template

        initial_state = _FakePromptCacheState()
        loaded = mlx_provider._LoadedModel(
            kind="vlm",
            model=types.SimpleNamespace(config={}),
            tok=object(),
            vlm_cache_state=initial_state,
        )

        with mock.patch.dict(
            sys.modules,
            {
                "mlx_vlm": fake_mlx_vlm,
                "mlx_vlm.prompt_utils": fake_prompt_utils,
                "mlx_vlm.generate": fake_generate_mod,
            },
        ), mock.patch.dict(os.environ, {"EVR_MLX_PROMPT_CACHE": "1"}):
            resp = mlx_provider._respond(
                loaded,
                {"operation": "chat", "messages": [{"role": "user", "content": "hi"}]},
                default_max_tokens=64,
            )

        self.assertEqual(attempts["count"], 2)
        self.assertEqual(resp["content"], "recovered")
        self.assertIsNot(loaded.vlm_cache_state, initial_state)

    def test_lm_prefix_cache_trims_and_reuses_shared_tokens(self):
        trimmed_amounts = []
        seen_prompts = []

        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_cache_mod = types.ModuleType("mlx_lm.models.cache")
        fake_models_mod = types.ModuleType("mlx_lm.models")

        class _Tok:
            def encode(self, s: str):
                return [ord(c) for c in s]

        def make_prompt_cache(model):
            return ["kv"]

        def can_trim_prompt_cache(cache):
            return True

        def trim_prompt_cache(cache, amount):
            trimmed_amounts.append(amount)

        def stream_generate(model, tok, prompt, prompt_cache=None, **kwargs):
            seen_prompts.append(list(prompt))
            yield types.SimpleNamespace(text="ok", token=999)

        fake_mlx_lm.generate = lambda *a, **kw: "fallback"
        fake_mlx_lm.stream_generate = stream_generate
        fake_cache_mod.make_prompt_cache = make_prompt_cache
        fake_cache_mod.can_trim_prompt_cache = can_trim_prompt_cache
        fake_cache_mod.trim_prompt_cache = trim_prompt_cache

        loaded = mlx_provider._LoadedModel(kind="lm", model=object(), tok=_Tok())

        with mock.patch.dict(
            sys.modules,
            {
                "mlx_lm": fake_mlx_lm,
                "mlx_lm.models": fake_models_mod,
                "mlx_lm.models.cache": fake_cache_mod,
            },
        ), mock.patch.dict(os.environ, {"EVR_MLX_PROMPT_CACHE": "1"}):
            r1 = mlx_provider._respond(
                loaded,
                {"operation": "chat", "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "a"}]},
                default_max_tokens=32,
            )
            r2 = mlx_provider._respond(
                loaded,
                {"operation": "chat", "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "b"}]},
                default_max_tokens=32,
            )

        self.assertEqual(r1["content"], "ok")
        self.assertEqual(r2["content"], "ok")
        self.assertGreater(r2.get("cached_tokens", 0), 0)
        self.assertEqual(len(trimmed_amounts), 1)
        self.assertLess(len(seen_prompts[1]), len(seen_prompts[0]))

    def test_lm_streaming_emits_deltas_skips_think_and_suppresses_tool_json(self):
        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_cache_mod = types.ModuleType("mlx_lm.models.cache")
        fake_models_mod = types.ModuleType("mlx_lm.models")

        class _Tok:
            def encode(self, s: str):
                return [ord(c) for c in s]

        sequences = [
            ["<think>", "internal", "</think>", "Hello", " ", "world"],
            ["<tool_call>", '{"name": "read_file", "arguments": {"path": "a.py"}}', "</tool_call>"],
            ["<tool_call>", '{"name": "read_file", "arguments": {"path": "b.py"}}', "</tool_call>"],
        ]
        call_idx = {"n": 0}

        def stream_generate(model, tok, prompt, prompt_cache=None, **kwargs):
            seq = sequences[call_idx["n"]]
            call_idx["n"] += 1
            for i, piece in enumerate(seq):
                yield types.SimpleNamespace(text=piece, token=100 + i)

        fake_mlx_lm.generate = lambda *a, **kw: "fallback"
        fake_mlx_lm.stream_generate = stream_generate
        fake_cache_mod.make_prompt_cache = lambda model: ["kv"]
        fake_cache_mod.can_trim_prompt_cache = lambda cache: True
        fake_cache_mod.trim_prompt_cache = lambda cache, amount: None

        loaded = mlx_provider._LoadedModel(kind="lm", model=object(), tok=_Tok())
        deltas_plain = []
        deltas_tool = []

        with mock.patch.dict(
            sys.modules,
            {
                "mlx_lm": fake_mlx_lm,
                "mlx_lm.models": fake_models_mod,
                "mlx_lm.models.cache": fake_cache_mod,
            },
        ), mock.patch.dict(os.environ, {"EVR_MLX_PROMPT_CACHE": "1"}):
            r_plain = mlx_provider._respond(
                loaded,
                {"operation": "chat", "messages": [{"role": "user", "content": "hi"}]},
                default_max_tokens=32,
                stream_cb=deltas_plain.append,
            )
            r_tool1 = mlx_provider._respond(
                loaded,
                {
                    "operation": "chat",
                    "messages": [{"role": "user", "content": "read a"}],
                    "tools": [{"type": "function", "function": {"name": "read_file"}}],
                },
                default_max_tokens=32,
                stream_cb=deltas_tool.append,
            )
            r_tool2 = mlx_provider._respond(
                loaded,
                {
                    "operation": "chat",
                    "messages": [{"role": "user", "content": "read b"}],
                    "tools": [{"type": "function", "function": {"name": "read_file"}}],
                },
                default_max_tokens=32,
                stream_cb=deltas_tool.append,
            )

        self.assertEqual("".join(deltas_plain), "Hello world")
        self.assertGreaterEqual(len(deltas_plain), 2)
        self.assertEqual(r_plain["content"], "Hello world")
        self.assertEqual(deltas_tool, [])
        self.assertEqual(len(r_tool1.get("tool_calls", [])), 1)
        self.assertEqual(len(r_tool2.get("tool_calls", [])), 1)
        id1 = r_tool1["tool_calls"][0]["id"]
        id2 = r_tool2["tool_calls"][0]["id"]
        self.assertTrue(id1.startswith("call_") and len(id1) == 13)
        self.assertNotEqual(id1, id2)

    def test_persistent_stream_json_lines_include_done_false_then_done_true(self):
        import io
        import json

        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_cache_mod = types.ModuleType("mlx_lm.models.cache")
        fake_models_mod = types.ModuleType("mlx_lm.models")

        class _Tok:
            def encode(self, s: str):
                return [ord(c) for c in s]

        def stream_generate(model, tok, prompt, prompt_cache=None, **kwargs):
            for i, piece in enumerate(("Hi", " ", "there")):
                yield types.SimpleNamespace(text=piece, token=200 + i)

        fake_mlx_lm.generate = lambda *a, **kw: "fallback"
        fake_mlx_lm.stream_generate = stream_generate
        fake_cache_mod.make_prompt_cache = lambda model: ["kv"]
        fake_cache_mod.can_trim_prompt_cache = lambda cache: True
        fake_cache_mod.trim_prompt_cache = lambda cache, amount: None

        loaded = mlx_provider._LoadedModel(kind="lm", model=object(), tok=_Tok())
        req_line = json.dumps({
            "operation": "chat",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }) + "\n"
        fake_stdin = io.StringIO(req_line)
        fake_stdout = io.StringIO()

        with mock.patch.dict(
            sys.modules,
            {
                "mlx_lm": fake_mlx_lm,
                "mlx_lm.models": fake_models_mod,
                "mlx_lm.models.cache": fake_cache_mod,
            },
        ), mock.patch.dict(os.environ, {"EVR_MLX_PROMPT_CACHE": "1"}), \
           mock.patch.object(mlx_provider, "_load_model", return_value=loaded), \
           mock.patch.object(sys, "argv", ["mlx_provider.py", "--model", "stub-model", "--persistent"]), \
           mock.patch.object(sys, "stdin", fake_stdin), \
           mock.patch.object(sys, "stdout", fake_stdout):
            rc = mlx_provider.main()

        self.assertEqual(rc, 0)
        lines = [json.loads(ln) for ln in fake_stdout.getvalue().splitlines() if ln.strip()]
        self.assertTrue(lines[0].get("ready"))
        self.assertIn("memory", lines[0])
        self.assertEqual(lines[0]["memory"]["accounting"], "active_plus_cache")
        delta_frames = lines[1:-1]
        self.assertGreaterEqual(len(delta_frames), 2)
        for frame in delta_frames:
            self.assertIn("delta", frame)
            self.assertIs(frame.get("done"), False)
        self.assertEqual("".join(f["delta"] for f in delta_frames), "Hi there")
        final_frame = lines[-1]
        self.assertIs(final_frame.get("done"), True)
        self.assertEqual(final_frame.get("content"), "Hi there")

    def test_harmony_channel_stripping_and_tool_call_extraction(self):
        raw = "<|channel|>analysis<|message|>thinking...<|end|><|start|>assistant<|channel|>final<|message|>Hello cleanly!<|return|>"
        self.assertEqual(mlx_provider._strip_reasoning_and_harmony(raw), "Hello cleanly!")

        tool_raw = (
            '<|channel|>analysis<|message|>Let us list.<|end|>'
            '<|start|>assistant<|channel|>commentary to=functions.run_terminal_command '
            '<|constrain|>json<|message|>{"command":"ls -la"}'
        )
        calls = mlx_provider._extract_tool_calls(tool_raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "run_terminal_command")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"command": "ls -la"})

    def test_degenerate_repetition_guard(self):
        self.assertTrue(mlx_provider._has_degenerate_repetition("We need" + "…" * 70, []))
        self.assertTrue(mlx_provider._has_degenerate_repetition("ok", [42] * 16))
        self.assertFalse(mlx_provider._has_degenerate_repetition("Normal helpful answer.", [1, 2, 3, 4, 5]))

    def test_cooperative_cancel_aborts_generation_and_clears_slot(self):
        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_cache_mod = types.ModuleType("mlx_lm.models.cache")
        fake_models_mod = types.ModuleType("mlx_lm.models")

        class _Tok:
            def encode(self, s: str):
                return [ord(c) for c in s]

        def stream_generate(model, tok, prompt, prompt_cache=None, **kwargs):
            yield types.SimpleNamespace(text="one ", token=1)
            mlx_provider._handle_cancel_signal(0, None)
            yield types.SimpleNamespace(text="two ", token=2)

        fake_mlx_lm.generate = lambda *a, **kw: "fallback"
        fake_mlx_lm.stream_generate = stream_generate
        fake_cache_mod.make_prompt_cache = lambda model: ["kv"]
        fake_cache_mod.can_trim_prompt_cache = lambda cache: True
        fake_cache_mod.trim_prompt_cache = lambda cache, amount: None

        loaded = mlx_provider._LoadedModel(kind="lm", model=object(), tok=_Tok())
        mlx_provider._reset_cancel()
        try:
            with mock.patch.dict(
                sys.modules,
                {
                    "mlx_lm": fake_mlx_lm,
                    "mlx_lm.models": fake_models_mod,
                    "mlx_lm.models.cache": fake_cache_mod,
                },
            ), mock.patch.dict(os.environ, {"EVR_MLX_PROMPT_CACHE": "1"}):
                resp = mlx_provider._respond(
                    loaded,
                    {"operation": "chat", "messages": [{"role": "user", "content": "hi"}]},
                    default_max_tokens=32,
                )
            self.assertEqual(resp.get("code"), "cancelled")
            self.assertEqual(resp.get("http_status"), 499)
            self.assertIsNone(loaded.lm_slots["default"].cache)
        finally:
            mlx_provider._reset_cancel()


if __name__ == "__main__":
    unittest.main()
