#!/usr/bin/env python3
"""Regression tests for the sandboxed benchmark runner (evr.evaluate_code)."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from evr import evaluate_code
from evr.evaluate_code import run_code
from evr.verifier import sandbox_available


class RunCodeSandboxTests(unittest.TestCase):
    def test_fails_closed_when_sandbox_unavailable(self):
        with patch.object(evaluate_code, "run_sandboxed_process", return_value=None):
            self.assertEqual(run_code("python", "print(1)"), (False, "sandbox_unavailable"))

    def test_never_runs_unsandboxed_when_unavailable(self):
        with patch.object(evaluate_code, "run_sandboxed_process", return_value=None) as runner:
            ran, _ = run_code("python", "print(1)")
        self.assertFalse(ran)
        self.assertEqual(runner.call_count, 1)


@unittest.skipUnless(sandbox_available(), "sandbox-exec is unavailable on this host")
class SandboxBoundaryTests(unittest.TestCase):
    maxDiff = None

    def test_benign_program_still_runs(self):
        ran, out = run_code("python", "print(6 * 7)")
        self.assertTrue(ran, out)
        self.assertIn("42", out)

    def test_generated_code_cannot_read_home_credentials(self):
        home = Path.home()
        token = home / ".evr" / "auth_token"
        target = str(token if token.is_file() else home / "Library")
        ran, out = run_code("python", f"print(open({target!r}, 'rb').read()[:64])")
        self.assertFalse(ran, "generated code read a path under the user's home directory")
        self.assertNotIn(str(home), out)

    def test_generated_code_cannot_write_outside_the_temp_dir(self):
        probe = Path(sys.executable).parent.parent / "evr-sandbox-write-probe.txt"
        ran, out = run_code("python", f"open({str(probe)!r}, 'w').write('x')")
        self.assertFalse(ran, "generated code wrote outside the sandbox temp directory")
        self.assertFalse(probe.exists())
        self.assertNotIn("Traceback", out)


if __name__ == "__main__":
    unittest.main()
