#!/usr/bin/env python3
"""NOVA Agent Computer — Dedicated Isolated Linux Workstation Provisioner.

Gives NOVA / Nova-Claw its own isolated computer (containerized Linux or VM)
with strict M5 32GB UMA memory caps, air-gapped network by default, dedicated
workspace volume, and a curated Kali/Debian defensive security toolset.

Supported runtimes (auto-detected):
  - podman (preferred rootless container runtime on macOS)
  - docker (Docker Desktop / OrbStack / Colima)
  - limactl / tart (full Linux/macOS VM via Apple Virtualization Framework)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_STATE_DIR = Path.home() / ".nova" / "agent-computer"
DEFAULT_IMAGE_NAME = "nova-agent-computer:latest"
DEFAULT_CONTAINER_NAME = "nova-computer"

AGENT_COMPUTER_DOCKERFILE = """\
# NOVA Agent Computer — Isolated Defensive & Engineering Workstation
# Base: Debian Bookworm Slim (swap to kalilinux/kali-rolling if full Kali apt repos are desired)
FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \\
    ca-certificates \\
    curl \\
    dnsutils \\
    git \\
    iproute2 \\
    jq \\
    netcat-openbsd \\
    nmap \\
    openssl \\
    python3 \\
    python3-venv \\
    ripgrep \\
    sqlite3 \\
    tshark \\
    whois \\
    binutils \\
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged agent user (never run agent workloads as root)
RUN useradd -m -s /bin/bash nova && mkdir -p /workspace && chown nova:nova /workspace

USER nova
WORKDIR /workspace
CMD ["sleep", "infinity"]
"""


@dataclass(frozen=True)
class AgentComputerSpec:
    name: str = DEFAULT_CONTAINER_NAME
    image: str = DEFAULT_IMAGE_NAME
    cpus: int = 4
    memory_gb: int = 4
    pids_limit: int = 256
    network_mode: str = "none"  # Air-gapped by default; opt-in "bridge" when needed
    workspace_host_dir: str = str(DEFAULT_STATE_DIR / "workspace")
    workspace_guest_dir: str = "/workspace"


def detect_runtimes() -> dict[str, Any]:
    """Detect available container and VM runtimes on the host."""
    candidates = ["podman", "docker", "orb", "limactl", "tart", "colima", "utmctl", "qemu-system-aarch64"]
    found = {name: shutil.which(name) for name in candidates}
    installed = [k for k, v in found.items() if v is not None]
    preferred = None
    for pref in ("podman", "docker", "limactl", "tart"):
        if found.get(pref):
            preferred = pref
            break
    return {
        "preferred_runtime": preferred,
        "installed": installed,
        "paths": found,
    }


def init_agent_computer(state_dir: Path = DEFAULT_STATE_DIR, spec: AgentComputerSpec | None = None) -> dict[str, Any]:
    """Create the isolated host workspace, Dockerfile, and spec.json for NOVA's computer."""
    cfg = spec or AgentComputerSpec(workspace_host_dir=str(state_dir / "workspace"))
    state_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = Path(cfg.workspace_host_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)

    dockerfile_path = state_dir / "Dockerfile"
    dockerfile_path.write_text(AGENT_COMPUTER_DOCKERFILE, encoding="utf-8")

    spec_path = state_dir / "spec.json"
    spec_path.write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")

    runtimes = detect_runtimes()
    rt = runtimes["preferred_runtime"] or "docker"

    return {
        "initialized": True,
        "state_dir": str(state_dir),
        "dockerfile": str(dockerfile_path),
        "spec_file": str(spec_path),
        "workspace_dir": str(ws_dir),
        "preferred_runtime": runtimes["preferred_runtime"],
        "commands": build_lifecycle_commands(rt, state_dir, cfg),
    }


def build_lifecycle_commands(runtime: str, state_dir: Path, spec: AgentComputerSpec) -> dict[str, list[str]]:
    """Construct deterministic, resource-capped build/start/exec/stop commands."""
    return {
        "build": [runtime, "build", "-t", spec.image, str(state_dir)],
        "start": [
            runtime, "run", "-d",
            "--name", spec.name,
            "--cpus", str(spec.cpus),
            "--memory", f"{spec.memory_gb}g",
            "--pids-limit", str(spec.pids_limit),
            "--network", spec.network_mode,
            "--security-opt", "no-new-privileges:true",
            "--cap-drop", "ALL",
            "-v", f"{spec.workspace_host_dir}:{spec.workspace_guest_dir}",
            spec.image,
        ],
        "exec_shell": [runtime, "exec", "-it", spec.name, "/bin/bash"],
        "stop": [runtime, "rm", "-f", spec.name],
    }


def check_runtime_daemon(runtime: str) -> dict[str, Any]:
    """Check whether the container runtime daemon/VM machine is currently running."""
    if not shutil.which(runtime):
        return {"runtime": runtime, "running": False, "detail": "binary not installed"}
    try:
        proc = subprocess.run([runtime, "info"], capture_output=True, text=True, timeout=8)
        return {
            "runtime": runtime,
            "running": proc.returncode == 0,
            "detail": "ready" if proc.returncode == 0 else (proc.stderr or proc.stdout).strip()[:300],
        }
    except Exception as exc:
        return {"runtime": runtime, "running": False, "detail": str(exc)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nova-agent-computer",
        description="Provision and manage NOVA's isolated Linux Agent Computer.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Detect VM/container runtimes and daemon readiness.")
    p_init = sub.add_parser("init", help="Initialize Dockerfile, spec.json, and isolated workspace.")
    p_init.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_init.add_argument("--network", default="none", choices=["none", "bridge"])
    p_init.add_argument("--memory-gb", type=int, default=4)
    p_init.add_argument("--cpus", type=int, default=4)

    args = parser.parse_args(argv)
    if args.cmd == "status":
        rt = detect_runtimes()
        daemon = check_runtime_daemon(rt["preferred_runtime"]) if rt["preferred_runtime"] else None
        print(json.dumps({"runtimes": rt, "daemon": daemon}, indent=2))
        return 0

    if args.cmd == "init":
        sd = Path(args.state_dir).expanduser().resolve()
        spec = AgentComputerSpec(
            cpus=args.cpus,
            memory_gb=args.memory_gb,
            network_mode=args.network,
            workspace_host_dir=str(sd / "workspace"),
        )
        print(json.dumps(init_agent_computer(sd, spec), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
