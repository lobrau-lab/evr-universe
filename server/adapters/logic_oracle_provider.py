#!/usr/bin/env python3
"""Command-provider adapter exposing evr/logic-oracle inside evrd."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure sibling package `logic_oracle` is importable whether run as script or zipapp
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from logic_oracle.engine import LogicOracleEngine
from logic_oracle.system_map import SystemMap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persistent", action="store_true", help="Run as persistent JSONL worker for evrd")
    parser.add_argument("--db-path", type=Path, default=None, help="Optional SQLite path for SystemMap")
    args = parser.parse_args()

    sysmap = SystemMap(db_path=args.db_path) if args.db_path else SystemMap()
    engine = LogicOracleEngine(system_map=sysmap)

    if args.persistent:
        sys.stdout.write(json.dumps({"ready": True}) + "\n")
        sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if req.get("operation") != "chat":
                    resp = {"error": f"unsupported operation: {req.get('operation')}"}
                else:
                    resp = engine.chat(req.get("messages") or [], req.get("tools"))
            except Exception as exc:
                resp = {"error": f"logic-oracle failed: {exc}"}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        return 0

    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as exc:
        print(f"invalid stdin json: {exc}", file=sys.stderr)
        return 1
    if req.get("operation") != "chat":
        print(f"unsupported operation: {req.get('operation')}", file=sys.stderr)
        return 1
    resp = engine.chat(req.get("messages") or [], req.get("tools"))
    print(json.dumps(resp, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
