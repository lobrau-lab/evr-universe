#!/usr/bin/env python3
import sys
sys.path.insert(0, '/Users/tk/projects/evr-universe')

from evr.verifier import run_sandboxed_process
import tempfile

print("=== TRACE ===")

with tempfile.TemporaryDirectory() as td:
    result = run_sandboxed_process(["python3", "-c", "print(42)"], td, timeout=5)
    
    if result is None:
        print("RESULT IS NONE")
        sys.exit(1)
    
    print(f"returncode: {result.returncode}")
    print(f"stdout: {repr(result.stdout)}")
    print(f"stderr: {repr(result.stderr[:200] if result.stderr else '')}")
    
    if result.returncode == 0 and "42" in (result.stdout or ""):
        print("SUCCESS!")
        sys.exit(0)
    else:
        print("FAILURE")
        sys.exit(1)
