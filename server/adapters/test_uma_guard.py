import json
import unittest
from collections import OrderedDict

import mlx_provider as mp


class _FakeMX:
    def __init__(self, active_mb: float, cache_mb: float, clear_drops_cache_to_mb: float = 0.0) -> None:
        self.active_bytes = int(active_mb * 1024 * 1024)
        self.cache_bytes = int(cache_mb * 1024 * 1024)
        self.clear_drops_cache_to_bytes = int(clear_drops_cache_to_mb * 1024 * 1024)
        self.cleared = 0

    def get_active_memory(self) -> int:
        return self.active_bytes

    def get_cache_memory(self) -> int:
        return self.cache_bytes

    def get_peak_memory(self) -> int:
        raise AssertionError("admission path must NEVER call mx.get_peak_memory()")

    def clear_cache(self) -> None:
        self.cleared += 1
        self.cache_bytes = min(self.cache_bytes, self.clear_drops_cache_to_bytes)


class TestUMAGuard(unittest.TestCase):
    def test_accounting_uses_active_plus_cache_never_peak(self) -> None:
        mx = _FakeMX(active_mb=8000, cache_mb=4000)
        tel = mp._enforce_memory_budget(
            "pre_load",
            budget_mb=24576,
            mx_module=mx,
            sysctl_fn=lambda: "24576",
        )
        self.assertEqual(tel["accounting"], "active_plus_cache")
        self.assertEqual(tel["active_mb"], 8000.0)
        self.assertEqual(tel["cache_mb"], 4000.0)
        self.assertEqual(tel["total_mb"], 12000.0)
        self.assertEqual(tel["iogpu_wired_limit_mb"], 24576)
        self.assertTrue(tel["iogpu_wired_limit_reliable"])

    def test_idle_lru_slot_eviction_recovers_memory(self) -> None:
        mx = _FakeMX(active_mb=18000, cache_mb=9000, clear_drops_cache_to_mb=2000)
        loaded = mp._LoadedModel(
            kind="lm",
            model=object(),
            tok=object(),
            lm_slots=OrderedDict([
                ("oldest", mp._KVSlot(tokens=[1])),
                ("newest", mp._KVSlot(tokens=[2])),
            ]),
        )
        tel = mp._enforce_memory_budget(
            "pre_generation",
            loaded=loaded,
            protected_key="newest",
            budget_mb=24576,
            mx_module=mx,
            sysctl_fn=lambda: "0",
        )
        self.assertNotIn("oldest", loaded.lm_slots)
        self.assertIn("newest", loaded.lm_slots)
        self.assertEqual(tel["evicted_slots"], 1)
        self.assertEqual(mx.cleared, 1)
        self.assertEqual(tel["iogpu_wired_limit_mb"], 0)
        self.assertFalse(tel["iogpu_wired_limit_reliable"])

    def test_active_slot_is_never_evicted_and_returns_503(self) -> None:
        mx = _FakeMX(active_mb=25000, cache_mb=2000, clear_drops_cache_to_mb=2000)
        loaded = mp._LoadedModel(
            kind="lm",
            model=object(),
            tok=object(),
            lm_slots=OrderedDict([("active-req", mp._KVSlot(tokens=[1, 2, 3]))]),
            active_slot_key="active-req",
        )
        with self.assertRaises(mp._MemoryPressureError) as ctx:
            mp._enforce_memory_budget(
                "pre_generation",
                loaded=loaded,
                protected_key="active-req",
                budget_mb=24576,
                mx_module=mx,
                sysctl_fn=lambda: None,
            )
        self.assertIn("active-req", loaded.lm_slots)
        self.assertEqual(ctx.exception.http_status, 503)
        self.assertEqual(ctx.exception.code, "uma_memory_pressure")
        self.assertIsNone(ctx.exception.telemetry["iogpu_wired_limit_mb"])
        self.assertFalse(ctx.exception.telemetry["iogpu_wired_limit_reliable"])
        encoded = json.dumps(ctx.exception.telemetry)
        self.assertIn('"iogpu_wired_limit_mb": null', encoded)

    def test_cancellation_during_memory_pressure(self) -> None:
        mx = _FakeMX(active_mb=25000, cache_mb=1000, clear_drops_cache_to_mb=1000)
        loaded = mp._LoadedModel(
            kind="lm",
            model=object(),
            tok=object(),
            lm_slots=OrderedDict([("idle-1", mp._KVSlot(tokens=[1])), ("active-1", mp._KVSlot(tokens=[2]))]),
            active_slot_key="active-1",
        )
        with self.assertRaises(mp._MemoryPressureError) as ctx:
            mp._enforce_memory_budget(
                "pre_generation",
                loaded=loaded,
                protected_key="active-1",
                budget_mb=24576,
                mx_module=mx,
                sysctl_fn=lambda: "0",
                cancelled=lambda: True,
            )
        self.assertIn("cancelled", str(ctx.exception))
        self.assertIn("active-1", loaded.lm_slots)
        self.assertEqual(ctx.exception.http_status, 503)

    def test_wired_limit_parsing_missing_zero_and_positive(self) -> None:
        self.assertEqual(mp._parse_wired_limit_mb(None), (None, False))
        self.assertEqual(mp._parse_wired_limit_mb(""), (None, False))
        self.assertEqual(mp._parse_wired_limit_mb("not-an-int"), (None, False))
        self.assertEqual(mp._parse_wired_limit_mb("0"), (0, False))
        self.assertEqual(mp._parse_wired_limit_mb("-5"), (-5, False))
        self.assertEqual(mp._parse_wired_limit_mb("24576\n"), (24576, True))

    def test_repeated_eviction_cycles_stay_stable(self) -> None:
        loaded = mp._LoadedModel(kind="lm", model=object(), tok=object())
        for i in range(10):
            loaded.lm_slots[f"s-{i}"] = mp._KVSlot(tokens=[i])
            mx = _FakeMX(active_mb=20000, cache_mb=6000, clear_drops_cache_to_mb=1000)
            tel = mp._enforce_memory_budget(
                "pre_generation",
                loaded=loaded,
                protected_key=f"s-{i}",
                budget_mb=24576,
                mx_module=mx,
                sysctl_fn=lambda: "0",
            )
            self.assertIn(f"s-{i}", loaded.lm_slots)
            self.assertLessEqual(tel["total_mb"], 24576)


if __name__ == "__main__":
    unittest.main()
