#!/usr/bin/env python3
"""Discovery and CMake build/run bridge for OpenNN (/Users/tk/projects/opennn) in evr-universe.

Note on licensing: OpenNN is licensed under AGPL-3.0-only (upstream third-party library).
Treat it strictly as an optional external C++ neural network backend; do not statically
embed AGPL code into Apache-2.0 first-party EVR binaries without explicit license review.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OPENNN_DIR = Path("/Users/tk/projects/opennn")
_VERSION_RE = re.compile(r"project\s*\(\s*OpenNN\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", re.IGNORECASE)


@dataclass(frozen=True)
class OpenNNStatus:
    root: str
    version: str | None
    license: str
    cmake_path: str | None
    build_dir: str
    built: bool
    examples: tuple[str, ...]
    header_count: int


def resolve_opennn_root(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        root = Path(explicit).expanduser().resolve()
    elif os.environ.get("EVR_OPENNN_DIR"):
        root = Path(os.environ["EVR_OPENNN_DIR"]).expanduser().resolve()
    else:
        root = DEFAULT_OPENNN_DIR
    if not (root / "CMakeLists.txt").is_file():
        raise FileNotFoundError(f"OpenNN checkout not found at {root} (missing CMakeLists.txt)")
    return root


def inspect_opennn(explicit_root: Path | str | None = None) -> OpenNNStatus:
    root = resolve_opennn_root(explicit_root)
    cmake_text = (root / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    m = _VERSION_RE.search(cmake_text)
    version = m.group(1) if m else None

    examples_dir = root / "examples"
    examples = tuple(
        sorted(p.name for p in examples_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    ) if examples_dir.is_dir() else ()

    src_dir = root / "opennn"
    headers = list(src_dir.rglob("*.h")) + list(src_dir.rglob("*.hpp")) if src_dir.is_dir() else []

    build_dir = root / "build"
    built = (build_dir / "bin").is_dir() or any(build_dir.glob("**/libopennn*")) if build_dir.is_dir() else False

    return OpenNNStatus(
        root=str(root),
        version=version,
        license="AGPL-3.0-only",
        cmake_path=shutil.which("cmake"),
        build_dir=str(build_dir),
        built=built,
        examples=examples,
        header_count=len(headers),
    )


def build_opennn(explicit_root: Path | str | None = None, *, build_tests: bool = False) -> Path:
    """Configure and build OpenNN with CMake into <root>/build."""
    root = resolve_opennn_root(explicit_root)
    cmake = shutil.which("cmake")
    if not cmake:
        raise FileNotFoundError("cmake not found in PATH; install with: brew install cmake")
    build_dir = root / "build"
    cfg = [
        cmake,
        "-S",
        str(root),
        "-B",
        str(build_dir),
        f"-DOpenNN_BUILD_TESTS={'ON' if build_tests else 'OFF'}",
    ]
    res = subprocess.run(cfg, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"cmake configure failed: {res.stderr.strip()}")
    bld = [cmake, "--build", str(build_dir), "--parallel"]
    res2 = subprocess.run(bld, capture_output=True, text=True, check=False)
    if res2.returncode != 0:
        raise RuntimeError(f"cmake build failed: {res2.stderr.strip()}")
    return build_dir
