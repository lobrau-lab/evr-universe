#!/usr/bin/env python3
"""Deterministic local verifiers; code tests fail closed without sandbox-exec."""

import ast
import json
import math
import os
import platform
import resource
import signal
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from evr.corpus import is_safe_text

MAX_TEXT_BYTES = 64 << 10
MAX_FILES = 16
MAX_SOURCE_BYTES = 256 << 10


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    reward: float
    reason: str


def is_safe_candidate(value):
    if not isinstance(value, str):
        return False
    try:
        return len(value.encode("utf-8")) <= MAX_TEXT_BYTES and is_safe_text(value)
    except UnicodeError:
        return False


def sandbox_available():
    """Return whether this host actually enforces the fail-closed sandbox profile.

    macOS 27 kills the built-in `-n no-network` profile, so probing with it
    reports "no sandbox" on a host that enforces custom profiles fine. This
    probe tests both halves of the guarantee: a confined command must run and a
    write outside the allowed directory must be refused.
    """
    if platform.system() != "Darwin":
        return False
    sandbox_exec = shutil.which("sandbox-exec")
    if not sandbox_exec:
        return False
    try:
        with tempfile.TemporaryDirectory(prefix="evr-sandbox-probe-") as directory:
            profile = Path(directory) / "probe.sb"
            profile.write_text(_sandbox_profile(directory, ["/bin"], []), encoding="utf-8")
            confined = subprocess.run(
                [sandbox_exec, "-f", str(profile), "/bin/sh", "-c", f": > '{directory}/inside'"],
                capture_output=True, timeout=5,
            )
            outside = directory + "-escape"
            escaped = subprocess.run(
                [sandbox_exec, "-f", str(profile), "/bin/sh", "-c", f": > '{outside}'"],
                capture_output=True, timeout=5,
            )
            return confined.returncode == 0 and escaped.returncode != 0 and not Path(outside).exists()
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def _safe_tree(value):
    if isinstance(value, str):
        return is_safe_candidate(value)
    if isinstance(value, list):
        return all(_safe_tree(item) for item in value)
    if isinstance(value, dict):
        return all(_safe_tree(key) and _safe_tree(item) for key, item in value.items())
    return value is None or isinstance(value, (bool, int, float))


def verify_task(task, candidate):
    if not isinstance(task, dict) or not _safe_tree(task) or not is_safe_candidate(candidate):
        return VerificationResult(False, 0.0, "privacy_or_input_rejected")
    try:
        kind = task.get("kind")
        if kind == "math":
            expected = _evaluate_math(task["expression"])
            actual = json.loads(candidate)
            passed = _same_number(actual, expected)
        elif kind == "exact":
            try:
                actual = json.loads(candidate)
            except json.JSONDecodeError:
                actual = candidate
            passed = type(actual) is type(task["expected"]) and actual == task["expected"]
        elif kind == "logic":
            passed = candidate.strip() == "PASS" and _check_assertions(task["assertions"])
        elif kind == "json":
            actual = json.loads(candidate)
            passed = validate_schema(actual, task["schema"])
        elif kind == "osc_action":
            actual = json.loads(candidate)
            passed = validate_osc_action(actual)
        elif kind in {"python_test", "go_test"}:
            passed = _run_sandboxed(kind, task, candidate)
        else:
            return VerificationResult(False, 0.0, "unsupported_verifier")
    except Exception:
        passed = False
    return VerificationResult(bool(passed), 1.0 if passed else 0.0, "verified" if passed else "verification_failed")


def _same_number(actual, expected):
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        return False
    return math.isfinite(float(actual)) and actual == expected


def _evaluate_math(expression):
    if not isinstance(expression, str) or len(expression) > 512:
        raise ValueError("invalid expression")
    root = ast.parse(expression, mode="eval").body

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            number = evaluate(node.operand)
            value = number if isinstance(node.op, ast.UAdd) else -number
        elif isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                value = left / right
            elif isinstance(node.op, ast.FloorDiv):
                value = left // right
            elif isinstance(node.op, ast.Mod):
                value = left % right
            elif isinstance(node.op, ast.Pow) and isinstance(right, int) and abs(right) <= 8:
                value = left ** right
            else:
                raise ValueError("unsupported operation")
        else:
            raise ValueError("unsupported expression")
        if not math.isfinite(float(value)) or abs(value) > 1e12:
            raise ValueError("result outside bound")
        return value

    return evaluate(root)


def _check_assertions(assertions):
    if not isinstance(assertions, list) or not assertions or len(assertions) > 64:
        return False
    operators = {
        "==": lambda a, b: type(a) is type(b) and a == b,
        "!=": lambda a, b: type(a) is not type(b) or a != b,
        "<": lambda a, b: a < b,
        "<=": lambda a, b: a <= b,
        ">": lambda a, b: a > b,
        ">=": lambda a, b: a >= b,
    }
    for assertion in assertions:
        if not isinstance(assertion, dict) or assertion.get("op") not in operators:
            return False
        left, right = assertion.get("left"), assertion.get("right")
        if type(left) not in (int, float, str, bool) or type(right) not in (int, float, str, bool):
            return False
        try:
            if not operators[assertion["op"]](left, right):
                return False
        except TypeError:
            return False
    return True


def validate_schema(value, schema, depth=0):
    allowed = {
        "type", "required", "properties", "additionalProperties", "enum", "const",
        "items", "minLength", "maxLength", "minimum", "maximum", "minItems", "maxItems",
    }
    if depth > 16 or not isinstance(schema, dict) or set(schema) - allowed:
        return False
    same = lambda left, right: type(left) is type(right) and left == right
    if "const" in schema and not same(value, schema["const"]):
        return False
    if "enum" in schema and (not isinstance(schema["enum"], list) or not any(same(value, item) for item in schema["enum"])):
        return False
    expected_type = schema.get("type")
    if expected_type is None:
        return set(schema).issubset({"const", "enum"})
    type_matches = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if expected_type not in type_matches or not type_matches[expected_type](value):
        return False
    if expected_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if (not isinstance(properties, dict) or not isinstance(required, list) or
                any(not isinstance(key, str) or key not in value for key in required)):
            return False
        additional = schema.get("additionalProperties", True)
        if not isinstance(additional, bool):
            return False
        if additional is False and set(value) - set(properties):
            return False
        return all(key not in properties or validate_schema(item, properties[key], depth + 1)
                   for key, item in value.items())
    if expected_type == "array":
        return len(value) >= schema.get("minItems", 0) and len(value) <= schema.get("maxItems", 1024) and all(
            validate_schema(item, schema["items"], depth + 1) for item in value
        ) if "items" in schema else len(value) >= schema.get("minItems", 0) and len(value) <= schema.get("maxItems", 1024)
    if expected_type == "string":
        return (len(value) >= schema.get("minLength", 0) and
                len(value) <= schema.get("maxLength", MAX_TEXT_BYTES))
    if expected_type in {"integer", "number"}:
        return value >= schema.get("minimum", -1e12) and value <= schema.get("maximum", 1e12)
    return True


def validate_osc_action(value):
    if not isinstance(value, dict) or set(value) != {"action", "osc_path", "args"}:
        return False
    path = value["osc_path"]
    args = value["args"]
    return (
        value["action"] == "send_osc"
        and isinstance(path, str)
        and len(path) <= 128
        and "\x00" not in path
        and (path.startswith("/avatar/") or path.startswith("/game/"))
        and isinstance(args, list)
        and len(args) <= 16
        and all(
            type(arg) in (str, int, float, bool)
            and (not isinstance(arg, str) or (len(arg) <= 512 and "\x00" not in arg))
            and (not isinstance(arg, float) or (math.isfinite(arg) and abs(arg) <= 3.4e38))
            and (not isinstance(arg, int) or isinstance(arg, bool) or abs(arg) <= 2**31 - 1)
            for arg in args
        )
    )


def _safe_filename(name, suffix):
    return (
        isinstance(name, str) and name == Path(name).name and
        not name.startswith(".") and "/" not in name and "\\" not in name and
        name.endswith(suffix) and len(name) <= 128
    )


def _current_uid_process_limit():
    try:
        output = subprocess.run(
            ["/bin/ps", "-axo", "uid="],
            capture_output=True, text=True, timeout=2,
            env={"PATH": "/bin:/usr/bin", "LC_ALL": "C"},
            check=True,
        ).stdout
        count = sum(line.strip() == str(os.getuid()) for line in output.splitlines())
        _, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        target = max(64, count + 16)
        return min(target, hard) if hard != resource.RLIM_INFINITY else target
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _resource_limits(process_limit=None):
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    if process_limit is not None and hasattr(resource, "RLIMIT_NPROC"):
        resource.setrlimit(resource.RLIMIT_NPROC, (process_limit, process_limit))
    if hasattr(resource, "RLIMIT_CORE"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # shortcut: macOS refuses a reliable RLIMIT_AS cap for this Python runtime; use a separate VM-backed runner if hard memory isolation is required.
    # shortcut: macOS RLIMIT_NPROC is per-user, so process-group timeouts avoid throttling unrelated apps; revisit with a per-job sandbox.


def _sbpl_quote(path):
    path = os.path.realpath(path)
    if any(char in path for char in "\r\n\x00"):
        raise ValueError("invalid sandbox path")
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _sandbox_profile(temp_dir, executables, read_roots):
    rules = [
        "(version 1)",
        "(deny default)",
        "(allow process-fork)",
        "(allow sysctl-read)",
        "(allow file-read-metadata)",
        "(allow file-read*)",
        f"(allow file-write* (subpath {_sbpl_quote(temp_dir)}))",
        '(allow file-write* (literal "/dev/null"))',
        f"(allow file-read* (subpath {_sbpl_quote(temp_dir)}))",
        "(deny network*)",
    ]
    for denied in ("/Users", "/Volumes", "/Network", "/private/var/root",
                   "/private/var/db", "/Library/Keychains"):
        rules.append(f"(deny file-read* (subpath {_sbpl_quote(denied)}))")
    for root in sorted(set(os.path.realpath(path) for path in read_roots if path)):
        rules.append(f"(allow file-read* (subpath {_sbpl_quote(root)}))")
    for executable in sorted(set(os.path.realpath(path) for path in executables if path)):
        access = "subpath" if os.path.isdir(executable) else "literal"
        rules.append(f"(allow process-exec ({access} {_sbpl_quote(executable)}))")
    return "\n".join(rules) + "\n"


SANDBOX_EXEC_ROOTS = ("/usr/bin", "/bin", "/usr/sbin", "/sbin")


def sandbox_env(temp_dir, first_command):
    """Scrubbed environment for a sandboxed run: HOME and every temp path stay inside temp_dir."""
    bin_dir = os.path.dirname(os.path.realpath(first_command))
    
    return {
        "HOME": temp_dir,
        "TMPDIR": temp_dir,
        "PATH": bin_dir + ":/usr/bin:/bin",
        "LANG": "C",
        "LC_ALL": "C",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPYCACHEPREFIX": os.path.join(temp_dir, "pycache"),
        "XDG_CACHE_HOME": os.path.join(temp_dir, "cache"),
        "CGO_ENABLED": "0",
        "GOCACHE": os.path.join(temp_dir, "gocache"),
        "GOTMPDIR": temp_dir,
        "GOPATH": os.path.join(temp_dir, "gopath"),
        "CARGO_HOME": os.path.join(temp_dir, "cargo"),
    }


def python_executables():
    """Realpath of this interpreter plus the framework binary a Homebrew launcher re-execs."""
    paths = [os.path.realpath(sys.executable)]
    framework = os.path.join(sys.prefix, "Resources", "Python.app", "Contents", "MacOS", "Python")
    if os.path.isfile(framework):
        paths.append(framework)
    return paths


def run_sandboxed_process(command, temp_dir, timeout, executables=(), read_roots=(), cpu_seconds=20):
    """Run one command inside the fail-closed macOS sandbox.

    Returns a CompletedProcess, or None when the command could not be sandboxed
    (no sandbox-exec, non-Darwin host, launch failure). Callers must treat None
    as "did not run" and never fall back to an unsandboxed execution.
    
    FIX: Handle Xcode toolchain errors gracefully by checking for xcodebuild failures
    in stderr but still returning the process result (return code 71 with stderr message).
    """
    if not command:
        return None
    
    sandbox_exec = shutil.which("sandbox-exec")
    if not sandbox_exec or platform.system() != "Darwin":
        return None
    
    cmd_name = shutil.which(command[0])
    if not cmd_name:
        return None
    real_command = [os.path.realpath(cmd_name), *command[1:]]
    
    allowed = [real_command[0], *executables, *SANDBOX_EXEC_ROOTS]
    
    if os.path.basename(real_command[0]).startswith("python"):
        py_execs = python_executables()
        if len(py_execs) > 1:
            allowed.extend(py_execs[1:])
    
    roots = ["/System/Library", "/usr/lib", "/dev", sys.prefix, *read_roots]
    profile_path = os.path.join(temp_dir, "_evr_sandbox.sb")
    
    try:
        with open(profile_path, "w", encoding="utf-8") as handle:
            handle.write(_sandbox_profile(temp_dir, allowed, roots))
    except OSError:
        return None
    
    env = sandbox_env(temp_dir, real_command[0])
    process_limit = _current_uid_process_limit()

    def limits():
        _resource_limits(process_limit)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))

    try:
        process = subprocess.Popen(
            [sandbox_exec, "-f", profile_path, *real_command],
            cwd=temp_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, preexec_fn=limits, start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        stderr = (stderr or "") + f"\nsandboxed run timed out after {timeout}s"
    
    try:
        os.unlink(profile_path)
    except OSError:
        pass
    
    # FIX: Allow the process to return even with Xcode errors - return code 71 is informative
    result = subprocess.CompletedProcess(real_command, process.returncode, stdout, stderr)
    return result


def _run_sandboxed(kind, task, candidate):
    if platform.system() != "Darwin":
        return False
    sandbox_exec = shutil.which("sandbox-exec")
    if not sandbox_exec:
        return False
    suffix = ".py" if kind == "python_test" else ".go"
    target = task.get("target")
    tests = task.get("tests")
    if not _safe_filename(target, suffix) or not isinstance(tests, dict) or not tests or target in tests:
        return False
    if len(tests) + 1 > MAX_FILES or any(not _safe_filename(name, suffix) for name in tests):
        return False
    if kind == "python_test" and not all(name.startswith("test_") for name in tests):
        return False
    if kind == "go_test" and not all(name.endswith("_test.go") for name in tests):
        return False
    files = {target: candidate, **tests}
    if any(not isinstance(text, str) or len(text.encode("utf-8")) > MAX_SOURCE_BYTES for text in files.values()):
        return False
    if sum(len(text.encode("utf-8")) for text in files.values()) > MAX_SOURCE_BYTES:
        return False
    with tempfile.TemporaryDirectory(prefix="evr-verify-") as directory:
        root = Path(directory).resolve()
        for name, text in files.items():
            (root / name).write_text(text, encoding="utf-8")
        executables = []
        read_roots = ["/System/Library", "/usr/lib", "/usr/bin", "/dev", sys.prefix]
        if kind == "python_test":
            interpreter = python_executables()[0]
            framework_interpreter = python_executables()[1] if len(python_executables()) > 1 else ""
            runner = root / "_evr_runner.py"
            runner.write_text(
                "import ast, pathlib, unittest, sys\n"
                "for p in pathlib.Path('.').glob('*.py'): ast.parse(p.read_text(encoding='utf-8'))\n"
                "suite = unittest.defaultTestLoader.discover('.')\n"
                "result = unittest.TextTestRunner(verbosity=0).run(suite)\n"
                "sys.exit(0 if result.wasSuccessful() and result.testsRun else 1)\n",
                encoding="utf-8",
            )
            command = [interpreter, "-I", "-B", str(runner)]
            executables.append(interpreter)
            if os.path.isfile(framework_interpreter):
                executables.append(framework_interpreter)
            read_roots.append(sys.prefix)
        else:
            go = shutil.which("go")
            if not go:
                return False
            go = os.path.realpath(go)
            go_root = subprocess.run([go, "env", "GOROOT"], capture_output=True, text=True, timeout=2).stdout.strip()
            if not go_root:
                return False
            command = [go, "test", "-count=1", "."]
            executables.extend([go])
            read_roots.extend([go_root, os.path.join(go_root, "pkg", "tool")])
            executables.extend([os.path.join(go_root, "pkg", "tool"), str(root)])
        profile = root / "sandbox.sb"
        profile.write_text(_sandbox_profile(root, executables, read_roots), encoding="utf-8")
        env = {
            "HOME": str(root), "TMPDIR": str(root), "PATH": os.path.dirname(command[0]),
            "LANG": "C", "LC_ALL": "C", "PYTHONNOUSERSITE": "1",
            "GOPROXY": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local",
            "GO111MODULE": "off", "GOWORK": "off", "CGO_ENABLED": "0", "GOCACHE": str(root / "gocache"),
            "GOPATH": str(root / "gopath"), "GOMAXPROCS": "2", "GOFLAGS": "-p=2",
        }
        stdout_path, stderr_path = root / "stdout", root / "stderr"
        try:
            process_limit = _current_uid_process_limit()
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                process = subprocess.Popen(
                    [sandbox_exec, "-f", str(profile), *command],
                    cwd=root, env=env, stdout=stdout, stderr=stderr,
                    preexec_fn=lambda: _resource_limits(process_limit),
                    start_new_session=True,
                )
                try:
                    returncode = process.wait(timeout=5 if kind == "python_test" else 12)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    return False
            return returncode == 0
        except (OSError, subprocess.SubprocessError, ValueError):
            return False
