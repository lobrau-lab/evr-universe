import tempfile
import unittest
from pathlib import Path

import numpy as np

from evr.neuroplastic import (
    AdapterBank,
    LoRAAdapter,
    MemoryStore,
    NeuroplasticRouter,
    promote_with_replay_gate,
    test_time_adapt,
)


class NeuroplasticEngineTests(unittest.TestCase):
    def test_memory_store_enforces_privacy_and_retrieves_similar_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memories.sqlite")
            with self.assertRaises(ValueError):
                store.add("api_key = sk-secret1234567890", domain="coding")

            store.add("evrd listens on 127.0.0.1:8080 with bearer auth", domain="coding")
            store.add("Nova-Claw uses Google A2A JSON-RPC on /a2a", domain="nova_claw")

            hits = store.search("which port does evrd listen on", top_k=1, min_score=0.1)
            self.assertEqual(len(hits), 1)
            self.assertIn("127.0.0.1:8080", hits[0]["text"])

    def test_router_selects_memory_then_adapter_then_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            store = MemoryStore(state / "memories.sqlite")
            bank = AdapterBank(state)

            coding = LoRAAdapter.create("coding", {"layers.0.output": (8, 8)}, rank=2)
            bank.save(coding)
            store.add("evr_hidden_state returns L2-normalized embeddings", domain="coding")

            router = NeuroplasticRouter(store, bank, memory_threshold=0.70)
            mem_route = router.route("evr_hidden_state returns L2-normalized embeddings")
            self.assertEqual(mem_route["target"], "memory")

            ad_route = router.route("fix a python bug in the git repo")
            self.assertEqual(ad_route["target"], "adapter")
            self.assertEqual(ad_route["domain"], "coding")

            core_route = router.route("tell me a short story about rain")
            self.assertEqual(core_route["target"], "core")

    def test_two_step_tta_adapts_without_mutating_frozen_core(self):
        rng = np.random.default_rng(11)
        base_w = rng.normal(0.0, 0.2, size=(6, 6)).astype(np.float32)
        base_snapshot = base_w.copy()
        base_weights = {"layers.0.output": base_w}

        x = rng.normal(0.0, 1.0, size=(8, 6)).astype(np.float32)
        target_delta = np.eye(6, dtype=np.float32) * 0.5
        y = x @ (base_w + target_delta).T

        adapter = LoRAAdapter.create("coding", {"layers.0.output": (6, 6)}, rank=2)
        adapted, stats = test_time_adapt(
            adapter,
            base_weights,
            [(x, y, "layers.0.output")],
            steps=2,
            lr=0.1,
        )
        self.assertTrue(stats["improved"])
        self.assertLess(stats["final_loss"], stats["initial_loss"])
        self.assertTrue(np.array_equal(base_weights["layers.0.output"], base_snapshot))
        self.assertGreater(float(np.linalg.norm(adapted.delta_for("layers.0.output"))), 0.0)

    def test_replay_gate_blocks_forgetting_and_supports_version_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = AdapterBank(tmp)
            v1 = LoRAAdapter.create("coding", {"layers.0.output": (4, 4)}, rank=2)
            res1 = promote_with_replay_gate(
                bank,
                v1,
                eval_fn=lambda ad: 0.40 if ad is None else 0.35,
                max_forgetting=0.05,
            )
            self.assertTrue(res1["promoted"])
            self.assertEqual(res1["version"], 1)

            # Good v2 improves replay loss -> promoted
            v2 = v1.copy()
            res2 = promote_with_replay_gate(
                bank,
                v2,
                eval_fn=lambda ad: 0.30 if ad is v2 else 0.35,
                max_forgetting=0.05,
            )
            self.assertTrue(res2["promoted"])
            self.assertEqual(res2["version"], 2)

            # Bad v3 regresses beyond max_forgetting -> rejected, active stays at v2
            v3 = v2.copy()
            res3 = promote_with_replay_gate(
                bank,
                v3,
                eval_fn=lambda ad: 0.90 if ad is v3 else 0.30,
                max_forgetting=0.05,
            )
            self.assertFalse(res3["promoted"])
            self.assertEqual(bank.load("coding").version, 2)

            # Rollback restores v1
            restored = bank.rollback("coding")
            self.assertEqual(restored.version, 1)
            self.assertEqual(bank.load("coding").version, 1)

    def test_prepare_prompt_formats_memory_and_adapter_routes(self):
        from evr.chat import prepare_prompt

        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memories.sqlite")
            bank = AdapterBank(tmp)
            bank.save(LoRAAdapter.create("coding", {"layers.0.output": (4, 4)}, rank=2))
            store.add("evrd listens on 127.0.0.1:8080", domain="coding")
            router = NeuroplasticRouter(store, bank, memory_threshold=0.70)

            mem_prompt, mem_dec = prepare_prompt("evrd listens on 127.0.0.1:8080", router)
            self.assertEqual(mem_dec["target"], "memory")
            self.assertIn("[Memory]", mem_prompt)

            ad_prompt, ad_dec = prepare_prompt("fix a python bug", router)
            self.assertEqual(ad_dec["target"], "adapter")
            self.assertTrue(ad_prompt.startswith("[Domain: coding]\n"))

    def test_mlx_lora_attaches_and_runs_tta_and_replay_without_mutating_core(self):
        from evr.train import MLX_AVAILABLE

        if not MLX_AVAILABLE:
            self.skipTest("MLX unavailable")
        import mlx.core as mx
        from evr.neuroplastic import (
            LoRALinear,
            attach_mlx_lora,
            detach_mlx_lora,
            evaluate_mlx_replay,
            test_time_adapt_mlx,
        )
        from evr.train import EVRModel

        model = EVRModel(vocab_size=16, hidden_size=4, n_layers=1, n_heads=1)
        core_before = np.asarray(model.layers[0].output.weight).copy()
        adapter = LoRAAdapter.create("coding", {"layers.0.output": (4, 4)}, rank=2)

        originals = attach_mlx_lora(model, adapter)
        self.assertIsInstance(model.layers[0].output, LoRALinear)
        detach_mlx_lora(model, originals)
        self.assertNotIsInstance(model.layers[0].output, LoRALinear)

        x = mx.array([[1, 2, 3]], dtype=mx.int32)
        y = mx.array([[2, 3, 4]], dtype=mx.int32)
        base_loss = evaluate_mlx_replay(model, None, [(x, y)])
        self.assertTrue(np.isfinite(base_loss))

        adapted, stats = test_time_adapt_mlx(model, adapter, [(x, y)], steps=2, lr=0.05)
        self.assertEqual(stats["steps"], 2)
        self.assertTrue(np.array_equal(np.asarray(model.layers[0].output.weight), core_before))
        ad_loss = evaluate_mlx_replay(model, adapted, [(x, y)])
        self.assertTrue(np.isfinite(ad_loss))


if __name__ == "__main__":
    unittest.main()
