import json
import sys
import tempfile
import unittest
from pathlib import Path

ADAPTERS_DIR = Path(__file__).resolve().parent
if str(ADAPTERS_DIR) not in sys.path:
    sys.path.insert(0, str(ADAPTERS_DIR))

from logic_oracle.engine import LogicOracleEngine
from logic_oracle.helpers import match_any, tokenize, try_safe_math
from logic_oracle.system_map import SystemMap


class LogicOracleTests(unittest.TestCase):
    def test_phrase_matching_and_safe_math(self):
        self.assertTrue(match_any("Do we have free will?", tokenize("Do we have free will?"), ("free will",)))
        self.assertFalse(match_any("You are great", tokenize("You are great"), ("what are you", "are you an ai")))
        self.assertEqual(try_safe_math("Calculate (12 + 8) * 3"), "(12 + 8) * 3 = 60")
        self.assertEqual(try_safe_math("sqrt 144"), "sqrt(144) = 12")
        self.assertIn("Division by zero", try_safe_math("10 / 0"))

    def test_system_map_and_multistep_tool_calling(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "ws"
            ws.mkdir()
            (ws / "demo.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
            smap = SystemMap(db_path=root / "map.db", json_path=root / "map.json", roots=[str(ws)])
            info = smap.refresh()
            self.assertEqual(info["total_files"], 1)
            self.assertEqual(smap.find_files("greet")[0]["name"], "demo.py")

            eng = LogicOracleEngine(system_map=smap)
            tools = [
                {"type": "function", "function": {"name": "read_file", "parameters": {}}},
                {"type": "function", "function": {"name": "write_file", "parameters": {}}},
                {"type": "function", "function": {"name": "run_terminal_command", "parameters": {}}},
            ]
            # Step 1: Ask to write and run a prime script -> emits write_file
            target = root / "primes.py"
            r1 = eng.chat(
                [{"role": "user", "content": f"Write a Python file at {target} that prints the first 5 prime numbers, then run it."}],
                tools=tools,
            )
            self.assertEqual(r1["finish_reason"], "tool_calls")
            self.assertEqual(r1["tool_calls"][0]["function"]["name"], "write_file")

            # Step 2: Tool returns success -> engine automatically chains run_terminal_command
            r2 = eng.chat(
                [
                    {"role": "user", "content": f"Write a Python file at {target} that prints the first 5 prime numbers, then run it."},
                    {"role": "assistant", "content": "", "tool_calls": r1["tool_calls"]},
                    {"role": "tool", "name": "write_file", "content": f"Wrote {target}"},
                ],
                tools=tools,
            )
            self.assertEqual(r2["finish_reason"], "tool_calls")
            self.assertEqual(r2["tool_calls"][0]["function"]["name"], "run_terminal_command")

            # Step 3: Nonexistent file honesty
            r3 = eng.chat(
                [
                    {"role": "user", "content": "Use read_file to inspect /tmp/missing_999.py"},
                    {"role": "tool", "name": "read_file", "content": "Error: File not found: /tmp/missing_999.py"},
                ],
                tools=tools,
            )
            self.assertIn("does not exist", r3["content"].lower())


if __name__ == "__main__":
    unittest.main()
