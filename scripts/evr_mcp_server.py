#!/usr/bin/env python3
"""Zero-dependency local stdio MCP Server exposing EVR-Universe Sovereign Brain tools to nod & NOVA.

Tools exposed via JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`):
  - emergency_search : Search EVR's built-in offline Emergency Library
  - emergency_edit   : Update/revise an Emergency Library entry
  - epistemic_gate   : Run Pyro/Bayesian Abstention Gate enforcing SOUL.md null-abstention
  - causal_step_sim  : Simulate workflow step failure blast radius before multi-step execution
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure evr package is importable when launched directly via stdio.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evr.emergency_library import EmergencyLibrary
from evr.pyro_bridge import BayesianAbstentionGate, EvidenceSignals, simulate_step_failure

TOOLS = [
    {
        "name": "emergency_search",
        "description": "Search EVR-Universe built-in offline Emergency Library (alternative medicine, nutrition, survival).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "lang": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "emergency_edit",
        "description": "Edit an existing offline Emergency Library entry (increments revision).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entry_id": {"type": "string"},
                "title": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["entry_id"],
        },
    },
    {
        "name": "epistemic_gate",
        "description": "Evaluate Bayesian Epistemic Abstention Gate before high-stakes actions (enforces SOUL.md).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "retrieval_consensus": {"type": "number"},
                "tool_successes": {"type": "integer"},
                "tool_failures": {"type": "integer"},
                "mean_logprob": {"type": "number"},
                "high_stakes": {"type": "boolean"},
            },
        },
    },
    {
        "name": "causal_step_sim",
        "description": "Simulate causal intervention do(step_k = failed) over a multi-step workflow.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "step_probs": {"type": "array", "items": {"type": "number"}},
                "failed_step_idx": {"type": "integer"},
                "fallback_recovery_prob": {"type": "number"},
            },
            "required": ["step_probs", "failed_step_idx"],
        },
    },
]


def handle_request(req: dict[str, Any], lib: EmergencyLibrary, gate: BayesianAbstentionGate) -> dict[str, Any]:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "evr-universe-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "emergency_search":
                out = lib.search(str(args.get("query", "")), lang=args.get("lang"))
            elif name == "emergency_edit":
                out = lib.edit_entry(
                    str(args["entry_id"]),
                    title=args.get("title"),
                    body=args.get("body"),
                )
            elif name == "epistemic_gate":
                sig = EvidenceSignals(
                    retrieval_consensus=args.get("retrieval_consensus"),
                    tool_successes=int(args.get("tool_successes", 0)),
                    tool_failures=int(args.get("tool_failures", 0)),
                    mean_logprob=args.get("mean_logprob"),
                )
                out = asdict(gate.evaluate(sig, high_stakes=bool(args.get("high_stakes", False))))
            elif name == "causal_step_sim":
                out = asdict(
                    simulate_step_failure(
                        [float(x) for x in args["step_probs"]],
                        int(args["failed_step_idx"]),
                        fallback_recovery_prob=float(args.get("fallback_recovery_prob", 0.0)),
                    )
                )
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"unknown tool: {name}"}}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out)}]},
            }
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}

    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"unknown method: {method}"}}


def main() -> int:
    lib = EmergencyLibrary()
    gate = BayesianAbstentionGate()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        else:
            if "id" not in req:
                continue  # JSON-RPC notification
            resp = handle_request(req, lib, gate)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
