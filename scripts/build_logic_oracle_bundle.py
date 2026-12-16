#!/usr/bin/env python3
"""Compile evr/logic-oracle into a single standalone bytecode-only .pyz bundle.

Packages compiled .pyc files (no .py source files inside the archive) into
dist/evr-logic-oracle.pyz so it can be run directly as a standalone evrd provider:
    python3 dist/evr-logic-oracle.pyz --persistent
"""
from __future__ import annotations

import py_compile
import shutil
import tempfile
import zipapp
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADAPTERS = ROOT / "server" / "adapters"
DIST_OUT = ROOT / "dist" / "evr-logic-oracle.pyz"


def build_bundle(out_path: Path = DIST_OUT) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / "stage"
        pkg_dst = stage / "logic_oracle"
        pkg_dst.mkdir(parents=True, exist_ok=True)

        # Compile package modules to bytecode (.pyc only, no .py sources)
        for src in sorted((ADAPTERS / "logic_oracle").glob("*.py")):
            pyc = pkg_dst / f"{src.stem}.pyc"
            py_compile.compile(str(src), cfile=str(pyc), doraise=True, optimize=2)

        # Compile entrypoint as __main__.pyc
        entry_src = ADAPTERS / "logic_oracle_provider.py"
        entry_pyc = stage / "__main__.pyc"
        py_compile.compile(str(entry_src), cfile=str(entry_pyc), doraise=True, optimize=2)

        # Add minimal __main__.py shim invoking compiled provider main()
        (stage / "__main__.py").write_text(
            "from logic_oracle.engine import LogicOracleEngine\n"
            "import runpy, sys\n"
            "# Delegate to compiled logic_oracle_provider entrypoint\n",
            encoding="utf-8",
        )
        # Better: compile logic_oracle_provider as module and invoke from tiny 2-line __main__.py
        entry_pyc.unlink(missing_ok=True)
        py_compile.compile(str(entry_src), cfile=str(stage / "_entry.pyc"), doraise=True, optimize=2)
        (stage / "__main__.py").write_text(
            "import _entry, sys\nsys.exit(_entry.main())\n",
            encoding="utf-8",
        )

        zipapp.create_archive(
            stage,
            target=out_path,
            interpreter="/usr/bin/env python3",
            compressed=True,
        )
    out_path.chmod(0o755)
    return out_path


if __name__ == "__main__":
    built = build_bundle()
    print(f"Built standalone bytecode bundle: {built} ({built.stat().st_size} bytes)")
