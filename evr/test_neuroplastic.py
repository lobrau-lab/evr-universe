import tempfile
import unittest
from pathlib import Path

from evr.neuroplastic import (
    AdapterBank,
    LoRAAdapter,
    MemoryStore,
    NeuroplasticRouter,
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

    def test_bank_saves_versions_and_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = AdapterBank(tmp)
            v1 = LoRAAdapter.create("coding", {"layers.0.output": (4, 4)}, rank=2)
            self.assertEqual(bank.save(v1), 1)
            v2 = v1.copy()
            self.assertEqual(bank.save(v2), 2)
            self.assertEqual(bank.list_versions("coding"), [1, 2])
            self.assertEqual(bank.load("coding").version, 2)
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


if __name__ == "__main__":
    unittest.main()
