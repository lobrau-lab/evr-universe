#!/usr/bin/env python3
"""NOVA Curated Security & Diagnostic Arsenal (Defensive & Authorized-Scope).

A Kali-inspired, curated security and systems-diagnostics toolkit for NOVA and
EVR-Universe. Designed strictly for defensive auditing, host posture checks,
forensics, link/smuggling protection, and authorized target inspection.

Authorization invariant:
  - Active network probes (e.g., nmap) default to loopback (127.0.0.1 / ::1).
  - Non-loopback active probing is refused unless `authorized=True` is explicitly
    supplied by the operator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import socket
import ssl
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evr.web_safety_tools import check_wheregoes, cyber_helpline_breach_report, emoji_decode

# Curated Kali-style defensive & audit categories mapped to real CLI binaries.
ARSENAL_CATALOG: dict[str, list[dict[str, str]]] = {
    "network_audit": [
        {"name": "nmap", "purpose": "Authorized port & service inventory", "brew": "nmap"},
        {"name": "tcpdump", "purpose": "Packet capture & traffic inspection", "brew": "tcpdump"},
        {"name": "tshark", "purpose": "Protocol dissection (Wireshark CLI)", "brew": "wireshark"},
        {"name": "lsof", "purpose": "Open sockets & process-to-port mapping", "brew": "(macOS builtin)"},
        {"name": "netstat", "purpose": "Routing table & listening socket audit", "brew": "(macOS builtin)"},
    ],
    "tls_dns_osint": [
        {"name": "openssl", "purpose": "TLS handshake, cert chain & crypto inspection", "brew": "openssl"},
        {"name": "dig", "purpose": "DNS record & DNSSEC inspection", "brew": "(macOS builtin)"},
        {"name": "whois", "purpose": "Domain & ASN ownership lookup", "brew": "(macOS builtin)"},
        {"name": "curl", "purpose": "HTTP header & endpoint verification", "brew": "curl"},
    ],
    "web_link_shield": [
        {"name": "web_safety_tools.py", "purpose": "WhereGoes link unshortening, Unicode smuggling & Cyber Helpline triage", "brew": "(evr-universe builtin)"},
    ],
    "binary_forensics": [
        {"name": "strings", "purpose": "Extract printable strings from binaries", "brew": "(macOS builtin)"},
        {"name": "codesign", "purpose": "Verify macOS binary signatures & entitlements", "brew": "(macOS builtin)"},
        {"name": "spctl", "purpose": "Assess macOS Gatekeeper trust policy", "brew": "(macOS builtin)"},
        {"name": "binwalk", "purpose": "Firmware & embedded file signature analysis", "brew": "binwalk"},
        {"name": "exiftool", "purpose": "Metadata extraction & sanitization check", "brew": "exiftool"},
        {"name": "radare2", "purpose": "Reverse engineering & binary disassembly", "brew": "radare2"},
    ],
    "code_and_supply_chain": [
        {"name": "rg", "purpose": "Fast secret/pattern & log hunting", "brew": "ripgrep"},
        {"name": "jq", "purpose": "Structured JSON/telemetry filtering", "brew": "jq"},
        {"name": "trivy", "purpose": "Container, SBOM & vulnerability scanning", "brew": "trivy"},
        {"name": "semgrep", "purpose": "Static security rule scanning", "brew": "semgrep"},
    ],
    "crypto_integrity": [
        {"name": "shasum", "purpose": "Cryptographic digest verification", "brew": "(macOS builtin)"},
        {"name": "sqlite3", "purpose": "Forensic SQLite WAL & PEP DB inspection", "brew": "sqlite"},
    ],
    "incident_response": [
        {"name": "cyber_helpline_report", "purpose": "Secret-safe breach report & containment checklist", "brew": "(evr-universe builtin)"},
    ],
}

_MAGIC_SIGNATURES: list[tuple[bytes, str]] = [
    (b"\x7fELF", "ELF binary"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit little-endian"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit big-endian"),
    (b"\xca\xfe\xba\xbe", "Mach-O Universal / Java class"),
    (b"MZ", "Windows PE / DOS executable"),
    (b"%PDF-", "PDF document"),
    (b"PK\x03\x04", "ZIP / JAR / Office archive"),
    (b"SQLite format 3\x00", "SQLite 3 database"),
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"IKMOD2", "EVR IKMOD2 knowledge module"),
    (b"#!", "Executable script (shebang)"),
]

_SECURITY_HEADERS = [
    "strict-transport-security",
    "content-security-policy",
    "x-frame-options",
    "x-content-type-options",
    "referrer-policy",
    "permissions-policy",
]


def inventory() -> dict[str, Any]:
    """Discover installed vs missing tools across all curated Arsenal categories."""
    categories: dict[str, list[dict[str, Any]]] = {}
    installed_count = 0
    total_count = 0
    missing_brew: list[str] = []

    for cat, items in ARSENAL_CATALOG.items():
        cat_rows: list[dict[str, Any]] = []
        for item in items:
            total_count += 1
            name = item["name"]
            if item["brew"] == "(evr-universe builtin)":
                path = str(REPO_ROOT / "evr" / "web_safety_tools.py")
                present = True
            else:
                path = shutil.which(name)
                present = path is not None
            if present:
                installed_count += 1
            elif not item["brew"].startswith("("):
                missing_brew.append(item["brew"])
            cat_rows.append({
                "name": name,
                "installed": present,
                "path": path,
                "purpose": item["purpose"],
                "brew_package": item["brew"],
            })
        categories[cat] = cat_rows

    return {
        "installed_count": installed_count,
        "total_count": total_count,
        "categories": categories,
        "optional_brew_install_cmd": (
            f"brew install {' '.join(sorted(set(missing_brew)))}" if missing_brew else None
        ),
    }


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    return round(-sum((c / length) * math.log2(c / length) for c in counts.values()), 4)


def identify_magic(head: bytes) -> str:
    for sig, label in _MAGIC_SIGNATURES:
        if head.startswith(sig):
            return label
    return "Unknown / plain data"


def file_forensics(file_path: str) -> dict[str, Any]:
    """Compute hashes, entropy, magic type, and hidden Unicode smuggling check on a file."""
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Not a regular file: {p}")

    raw = p.read_bytes()
    head = raw[:64]
    text_sample = raw[:262144].decode("utf-8", errors="ignore")
    stego = emoji_decode(text_sample)

    return {
        "path": str(p),
        "size_bytes": len(raw),
        "magic_type": identify_magic(head),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "sha512": hashlib.sha512(raw).hexdigest(),
        "shannon_entropy": shannon_entropy(raw),
        "high_entropy_packed_or_encrypted": shannon_entropy(raw) >= 7.2,
        "hidden_unicode_smuggling_detected": stego["has_hidden_data"],
        "hidden_payload_count": stego["payload_count"],
    }


def tls_inspect(host: str, port: int = 443, timeout: int = 10) -> dict[str, Any]:
    """Inspect a remote TLS endpoint's certificate subject, issuer, SANs, expiry, and cipher."""
    ctx = ssl.create_default_context()
    with socket.create_connection((host, port), timeout=timeout) as sock:
        with ctx.wrap_socket(sock, server_hostname=host) as ssock:
            cert = ssock.getpeercert() or {}
            cipher = ssock.cipher()
            return {
                "host": host,
                "port": port,
                "tls_version": ssock.version(),
                "cipher": cipher[0] if cipher else None,
                "cipher_bits": cipher[2] if cipher else None,
                "subject": dict(x[0] for x in cert.get("subject", [])),
                "issuer": dict(x[0] for x in cert.get("issuer", [])),
                "not_before": cert.get("notBefore"),
                "not_after": cert.get("notAfter"),
                "san_dns": [v for k, v in cert.get("subjectAltName", []) if k == "DNS"],
            }


def http_security_headers(url: str, timeout: int = 10) -> dict[str, Any]:
    """Vet URL via WhereGoes shield first, then audit HTTP security response headers."""
    vet = check_wheregoes(url, timeout=timeout)
    if not vet["safe_to_open"]:
        return {
            "url": url,
            "blocked_by_link_shield": True,
            "link_shield": vet,
            "present_headers": {},
            "missing_headers": _SECURITY_HEADERS,
        }

    target = vet["final_url"] or url
    req = urllib.request.Request(
        target,
        method="HEAD",
        headers={"User-Agent": "EVR-NOVA-Arsenal/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_headers = {k.lower(): v for k, v in resp.headers.items()}
        status = getattr(resp, "status", resp.getcode())

    present = {h: raw_headers[h] for h in _SECURITY_HEADERS if h in raw_headers}
    missing = [h for h in _SECURITY_HEADERS if h not in raw_headers]
    score = round((len(present) / len(_SECURITY_HEADERS)) * 100.0, 1)
    return {
        "url": target,
        "status": status,
        "blocked_by_link_shield": False,
        "security_header_score": score,
        "present_headers": present,
        "missing_headers": missing,
        "link_shield": {"risk_level": vet["risk_level"], "hop_count": vet["hop_count"]},
    }


def _run_cmd_safe(cmd: list[str], timeout: int = 10) -> dict[str, Any]:
    if not shutil.which(cmd[0]):
        return {"available": False, "returncode": None, "output": None}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (proc.stdout or proc.stderr or "").strip()
        return {"available": True, "returncode": proc.returncode, "output": out[:4000]}
    except Exception as exc:
        return {"available": True, "returncode": -1, "output": str(exc)}


def host_posture() -> dict[str, Any]:
    """Read-only macOS local security posture snapshot (Gatekeeper, SIP, listening ports)."""
    return {
        "gatekeeper": _run_cmd_safe(["spctl", "--status"]),
        "sip": _run_cmd_safe(["csrutil", "status"]),
        "listening_tcp_ports": _run_cmd_safe(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN"]),
    }


def authorized_nmap_audit(target: str = "127.0.0.1", authorized: bool = False, timeout: int = 30) -> dict[str, Any]:
    """Run a fast TCP service audit via nmap. Non-loopback targets require authorized=True."""
    clean_target = target.strip()
    is_loopback = clean_target in {"127.0.0.1", "::1", "localhost"}
    if not is_loopback and not authorized:
        return {
            "executed": False,
            "target": clean_target,
            "error": "Refused non-loopback active scan without explicit --authorized flag.",
        }
    if not shutil.which("nmap"):
        return {
            "executed": False,
            "target": clean_target,
            "error": "nmap is not installed (run: brew install nmap).",
        }
    proc = subprocess.run(
        ["nmap", "-sT", "-F", "--open", clean_target],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {
        "executed": True,
        "target": clean_target,
        "returncode": proc.returncode,
        "output": (proc.stdout or proc.stderr or "").strip()[:8000],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nova-arsenal",
        description="NOVA Curated Defensive Security & Diagnostics Arsenal.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inventory", help="List installed and optional Kali-style defensive tools.")

    p_f = sub.add_parser("file-forensics", help="Hash, entropy, magic type, and Unicode smuggling scan.")
    p_f.add_argument("path")

    p_tls = sub.add_parser("tls-inspect", help="Inspect remote TLS certificate and cipher.")
    p_tls.add_argument("host")
    p_tls.add_argument("--port", type=int, default=443)

    p_hdr = sub.add_parser("http-headers", help="Vet link via WhereGoes and audit HTTP security headers.")
    p_hdr.add_argument("url")

    sub.add_parser("host-posture", help="Inspect local macOS Gatekeeper, SIP, and listening ports.")

    p_nm = sub.add_parser("nmap-audit", help="Run fast TCP audit (loopback by default; --authorized for external).")
    p_nm.add_argument("--target", default="127.0.0.1")
    p_nm.add_argument("--authorized", action="store_true")

    p_br = sub.add_parser("breach-report", help="Delegate to Cyber Helpline breach triage report.")
    p_br.add_argument("--type", dest="incident_type", default="general")
    p_br.add_argument("--summary", default="")

    args = parser.parse_args(argv)
    if args.cmd == "inventory":
        out = inventory()
    elif args.cmd == "file-forensics":
        out = file_forensics(args.path)
    elif args.cmd == "tls-inspect":
        out = tls_inspect(args.host, port=args.port)
    elif args.cmd == "http-headers":
        out = http_security_headers(args.url)
    elif args.cmd == "host-posture":
        out = host_posture()
    elif args.cmd == "nmap-audit":
        out = authorized_nmap_audit(target=args.target, authorized=args.authorized)
    elif args.cmd == "breach-report":
        out = cyber_helpline_breach_report(incident_type=args.incident_type, summary=args.summary)
    else:
        return 1

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
