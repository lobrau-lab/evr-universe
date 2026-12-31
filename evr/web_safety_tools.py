#!/usr/bin/env python3
"""EVR-Universe Web Safety, Covert Emoji & Breach Response Tools.

Zero-dependency stdlib module providing three security & utility abilities:
  1. WhereGoes Link Shield (`wheregoes.com` / `api.wheregoes.com/v1/route`)
     Protects models and users from shortened, obfuscated, or malicious links
     by tracing redirect chains before opening or fetching content.
  2. Paul Butler Emoji Steganography (`emoji.paulbutler.org`)
     Encodes/decodes silly covert messages using Unicode Variation Selectors
     (U+FE00..U+FE0F and U+E0100..U+E01EF) and detects hidden prompt smuggling.
  3. The Cyber Helpline Breach Triage & Report (`thecyberhelpline.com`)
     Generates a structured, secret-safe incident report, containment checklist,
     and official Cyber Helpline intake/guide links in the event of a breach.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

WHEREGOES_API_URL = "https://api.wheregoes.com/v1/route"
WHEREGOES_WEB_URL = "https://wheregoes.com/"
EMOJI_TOOL_URL = "https://emoji.paulbutler.org/"
CYBER_HELPLINE_HOME = "https://www.thecyberhelpline.com/"
CYBER_HELPLINE_GETHELP = "https://www.thecyberhelpline.com/gethelp"
CYBER_HELPLINE_GUIDES = "https://www.thecyberhelpline.com/guides-2"

# Variation Selectors mapping used by emoji.paulbutler.org:
#   byte 0..15   -> U+FE00..U+FE0F
#   byte 16..255 -> U+E0100..U+E01EF
_VS_BMP_START = 0xFE00
_VS_BMP_END = 0xFE0F
_VS_SUPP_START = 0xE0100
_VS_SUPP_END = 0xE01EF


# ---------------------------------------------------------------------------
# 1. emoji.paulbutler.org — Unicode Variation Selector Steganography
# ---------------------------------------------------------------------------

def _byte_to_vs(byte_val: int) -> str:
    if byte_val < 16:
        return chr(_VS_BMP_START + byte_val)
    return chr(_VS_SUPP_START + (byte_val - 16))


def _vs_to_byte(ch: str) -> int | None:
    cp = ord(ch)
    if _VS_BMP_START <= cp <= _VS_BMP_END:
        return cp - _VS_BMP_START
    if _VS_SUPP_START <= cp <= _VS_SUPP_END:
        return (cp - _VS_SUPP_START) + 16
    return None


def emoji_encode(message: str, carrier: str = "😊") -> dict[str, Any]:
    """Hide a UTF-8 message inside a carrier emoji/character (emoji.paulbutler.org compatible)."""
    base = (carrier or "😊").rstrip("\ufe0e\ufe0f") or "😊"
    raw = message.encode("utf-8")
    encoded = base + "".join(_byte_to_vs(b) for b in raw)
    return {
        "carrier": base,
        "encoded": encoded,
        "byte_length": len(raw),
        "codepoint_length": len(encoded),
        "reference": EMOJI_TOOL_URL,
    }


def emoji_decode(text: str) -> dict[str, Any]:
    """Extract hidden Variation Selector payloads from text (also detects prompt smuggling)."""
    payloads: list[str] = []
    current_chars: list[str] = []

    def _flush() -> None:
        if not current_chars:
            return
        # A single standalone U+FE0E/U+FE0F is a normal text/emoji presentation selector, not smuggling.
        if len(current_chars) == 1 and ord(current_chars[0]) in (0xFE0E, 0xFE0F):
            current_chars.clear()
            return
        raw = bytes(_vs_to_byte(c) for c in current_chars)  # type: ignore[misc]
        payloads.append(raw.decode("utf-8", errors="replace"))
        current_chars.clear()

    for ch in text:
        if _vs_to_byte(ch) is not None:
            current_chars.append(ch)
        else:
            _flush()
    _flush()

    return {
        "has_hidden_data": bool(payloads),
        "payload_count": len(payloads),
        "decoded": payloads[0] if len(payloads) == 1 else ("\n".join(payloads) if payloads else ""),
        "payloads": payloads,
        "visible_text": emoji_strip(text),
        "reference": EMOJI_TOOL_URL,
    }


def emoji_strip(text: str) -> str:
    """Remove all Variation Selector steganography codepoints from text."""
    return "".join(ch for ch in text if _vs_to_byte(ch) is None)


# ---------------------------------------------------------------------------
# 2. wheregoes.com — Link Redirect Shield
# ---------------------------------------------------------------------------

def _is_private_or_loopback_host(hostname: str) -> bool:
    host = (hostname or "").strip().lower().rstrip(".")
    if not host or host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            addr = info[4][0]
            ip = ipaddress.ip_address(addr)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return True
    except OSError:
        # Unresolvable host is handled by caller/request layer; do not classify as private.
        return False
    return False


def _assess_url_risk(url: str, hops: list[dict[str, Any]]) -> tuple[str, bool, list[str]]:
    warnings: list[str] = []
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()

    if scheme not in {"http", "https"}:
        warnings.append(f"Blocked non-HTTP(S) URL scheme: '{scheme or 'missing'}'")
        return "blocked", False, warnings

    if emoji_decode(url)["has_hidden_data"]:
        warnings.append("URL contains hidden Unicode Variation Selector smuggling bytes.")

    if "@" in (parsed.netloc or ""):
        warnings.append("URL contains embedded userinfo ('@'), a common phishing obfuscation.")

    if "xn--" in (parsed.hostname or "").lower():
        warnings.append("URL hostname uses punycode (IDN) which can mask lookalike domains.")

    try:
        if parsed.hostname:
            ipaddress.ip_address(parsed.hostname.strip("[]"))
            warnings.append("URL points directly to a raw IP address instead of a domain name.")
    except ValueError:
        pass

    final_url = hops[-1]["url"] if hops else url
    final_parsed = urllib.parse.urlparse(final_url)

    if scheme == "https" and (final_parsed.scheme or "").lower() == "http":
        warnings.append("Redirect chain downgrades from HTTPS to plaintext HTTP.")

    if len(hops) > 5:
        warnings.append(f"Excessive redirect chain length ({len(hops)} hops).")

    distinct_hosts = {
        (urllib.parse.urlparse(h["url"]).hostname or "").lower()
        for h in hops
        if h.get("url")
    }
    if len(distinct_hosts) >= 3:
        warnings.append(f"Redirect chain crosses {len(distinct_hosts)} distinct domains.")

    if "xn--" in (final_parsed.hostname or "").lower() and "punycode" not in " ".join(warnings):
        warnings.append("Final destination uses punycode (IDN).")

    if any("Blocked" in w or "smuggling" in w or "userinfo" in w for w in warnings):
        return "high", False, warnings
    if warnings:
        return "medium", True, warnings
    return "low", True, warnings


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _trace_via_wheregoes_api(url: str, api_token: str, timeout: int) -> dict[str, Any]:
    payload = json.dumps({
        "optional_fields_route": [],
        "follow": [{"url": url}],
    }).encode("utf-8")
    req = urllib.request.Request(
        WHEREGOES_API_URL,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-WhereGoes-Access-Token": api_token,
            "User-Agent": "EVR-Universe-LinkShield/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))

    hops: list[dict[str, Any]] = []
    # Normalize WhereGoes API route output into standard hop records.
    routes = body.get("routes") or body.get("follow") or body.get("data") or []
    if isinstance(routes, list) and routes:
        first = routes[0] if isinstance(routes[0], dict) else {}
        chain = first.get("redirects") or first.get("hops") or first.get("route") or []
        if isinstance(chain, list):
            for item in chain:
                if isinstance(item, dict):
                    hops.append({
                        "url": str(item.get("url") or item.get("location") or ""),
                        "status": item.get("status_code") or item.get("status"),
                    })
    if not hops:
        hops.append({"url": url, "status": None})

    return {"hops": hops, "raw_api_response": body}


def _trace_local_head(url: str, max_hops: int, timeout: int) -> tuple[list[dict[str, Any]], list[str]]:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    hops: list[dict[str, Any]] = []
    extra_warnings: list[str] = []
    current = url

    for _ in range(max_hops):
        parsed = urllib.parse.urlparse(current)
        if (parsed.scheme or "").lower() not in {"http", "https"}:
            extra_warnings.append(f"Stopped redirect into non-HTTP(S) scheme: {parsed.scheme}")
            break
        if _is_private_or_loopback_host(parsed.hostname or ""):
            extra_warnings.append(f"Blocked SSRF hop into private/loopback host: {parsed.hostname}")
            hops.append({"url": current, "status": "blocked_ssrf"})
            break

        req = urllib.request.Request(
            current,
            method="HEAD",
            headers={"User-Agent": "EVR-Universe-LinkShield/1.0 (no-body-trace)"},
        )
        status: int | str | None = None
        location: str | None = None
        try:
            with opener.open(req, timeout=timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                location = resp.headers.get("Location")
        except urllib.error.HTTPError as exc:
            status = exc.code
            location = exc.headers.get("Location") if exc.headers else None
        except Exception as exc:
            hops.append({"url": current, "status": f"error: {type(exc).__name__}"})
            extra_warnings.append(f"Trace stopped due to network/transport error: {exc}")
            break

        hops.append({"url": current, "status": status})
        if status in {301, 302, 303, 307, 308} and location:
            current = urllib.parse.urljoin(current, location)
        else:
            break

    return hops, extra_warnings


def check_wheregoes(
    url: str,
    api_token: str | None = None,
    max_hops: int = 12,
    timeout: int = 15,
    offline_static_only: bool = False,
) -> dict[str, Any]:
    """Trace a URL using WhereGoes API (if token set) or safe local HEAD fallback."""
    cleaned_url = url.strip()
    token = api_token or os.environ.get("WHEREGOES_API_TOKEN") or ""
    parsed = urllib.parse.urlparse(cleaned_url)

    if (parsed.scheme or "").lower() not in {"http", "https"}:
        risk, safe, warnings = _assess_url_risk(cleaned_url, [])
        return {
            "input_url": cleaned_url,
            "final_url": None,
            "source": "static_block",
            "hops": [],
            "hop_count": 0,
            "risk_level": risk,
            "safe_to_open": safe,
            "warnings": warnings,
            "wheregoes_web_url": WHEREGOES_WEB_URL,
        }

    source = "static_only"
    hops: list[dict[str, Any]] = []
    extra_warnings: list[str] = []

    if not offline_static_only:
        if token:
            try:
                api_res = _trace_via_wheregoes_api(cleaned_url, token, timeout=timeout)
                hops = api_res["hops"]
                source = "wheregoes_api"
            except Exception as exc:
                extra_warnings.append(f"WhereGoes API call failed ({exc}); fell back to local HEAD trace.")
                hops, local_warns = _trace_local_head(cleaned_url, max_hops=max_hops, timeout=timeout)
                extra_warnings.extend(local_warns)
                source = "local_head_trace"
        else:
            hops, local_warns = _trace_local_head(cleaned_url, max_hops=max_hops, timeout=timeout)
            extra_warnings.extend(local_warns)
            source = "local_head_trace"
    else:
        hops = [{"url": cleaned_url, "status": "not_fetched"}]

    risk, safe, warnings = _assess_url_risk(cleaned_url, hops)
    warnings.extend(extra_warnings)
    if any("SSRF" in w for w in extra_warnings):
        risk = "blocked"
        safe = False

    final_url = hops[-1]["url"] if hops else cleaned_url
    return {
        "input_url": cleaned_url,
        "final_url": final_url,
        "source": source,
        "hops": hops,
        "hop_count": len(hops),
        "risk_level": risk,
        "safe_to_open": safe,
        "warnings": warnings,
        "wheregoes_web_url": WHEREGOES_WEB_URL,
    }


# ---------------------------------------------------------------------------
# 3. thecyberhelpline.com — Breach Triage & Incident Report Builder
# ---------------------------------------------------------------------------

_BREACH_GUIDES: dict[str, dict[str, Any]] = {
    "account_takeover": {
        "label": "Account Takeover / Unauthorized Access",
        "guide_url": CYBER_HELPLINE_GETHELP,
        "steps": [
            "Revoke active sessions and sign out all devices immediately.",
            "Reset passwords from a clean, known-good device using unique credentials.",
            "Enable hardware or app-based MFA (avoid SMS where possible) and rotate recovery codes.",
            "Audit email forwarding rules, OAuth apps, API keys, and SSH keys for persistence.",
        ],
    },
    "data_breach": {
        "label": "Data Breach / Credential or Secret Exposure",
        "guide_url": CYBER_HELPLINE_GETHELP,
        "steps": [
            "Identify exact scope: which files, repositories, API keys, or personal records were exposed.",
            "Revoke and rotate every exposed API token, signing key, and database credential.",
            "Preserve audit logs, access timestamps, and IP records without overwriting volatile state.",
            "Submit an intake case to The Cyber Helpline and check statutory breach notification deadlines.",
        ],
    },
    "ransomware": {
        "label": "Ransomware / Malware Compromise",
        "guide_url": CYBER_HELPLINE_GETHELP,
        "steps": [
            "Disconnect affected machines from Wi-Fi/Ethernet immediately to stop lateral movement.",
            "Do NOT pay the ransom or wipe the disk before preserving forensic indicators and ransom notes.",
            "Verify offline backups on a separate clean system before attempting recovery.",
            "Contact The Cyber Helpline and law enforcement (Action Fraud UK / FBI IC3 US).",
        ],
    },
    "phishing": {
        "label": "Phishing / Malicious Link Interaction",
        "guide_url": CYBER_HELPLINE_GUIDES,
        "steps": [
            "Do not re-open the link; trace it safely via WhereGoes and save the full headers/URL.",
            "If credentials were entered, change that password immediately everywhere it was reused.",
            "Revoke active OAuth/browser sessions and run an endpoint malware scan.",
            "Report the phishing domain and submit details to The Cyber Helpline if compromised.",
        ],
    },
    "harassment": {
        "label": "Online Harassment / Stalking",
        "guide_url": "https://www.thecyberhelpline.com/guides/online-harassment",
        "steps": [
            "Preserve evidence (full-page screenshots with timestamps, URLs, and raw message headers).",
            "Lock down account privacy settings, location sharing, and linked social profiles.",
            "Do not engage with the perpetrator; document every incident chronologically.",
            "Use The Cyber Helpline's Online Harassment guide and intake portal for victim support.",
        ],
    },
    "doxxing": {
        "label": "Outing / Doxxing",
        "guide_url": "https://www.thecyberhelpline.com/guides/outing",
        "steps": [
            "Capture timestamped evidence of exposed personal information and hosting URLs.",
            "Submit platform takedown / privacy removal requests and search-engine de-indexing requests.",
            "Harden primary email, phone carrier (SIM-swap PIN), and financial accounts.",
            "Consult The Cyber Helpline's Outing/Doxxing guide and open a support case.",
        ],
    },
    "general": {
        "label": "General Cyber Incident / Security Breach",
        "guide_url": CYBER_HELPLINE_GETHELP,
        "steps": [
            "Contain first: isolate compromised accounts, tokens, or network hosts.",
            "Preserve evidence: export logs, screenshots, suspicious URLs, and UTC timestamps.",
            "Do not paste raw passwords, private keys, or live tokens into external reports.",
            "Start triage at The Cyber Helpline (https://www.thecyberhelpline.com/gethelp).",
        ],
    },
}


def _fetch_public_page_title(url: str, timeout: int = 10) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": "EVR-Universe-BreachHelper/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(32768).decode("utf-8", errors="replace")
            m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.IGNORECASE | re.DOTALL)
            title = re.sub(r"\s+", " ", m.group(1)).strip() if m else None
            return {"reachable": True, "status": getattr(resp, "status", resp.getcode()), "title": title}
    except Exception as exc:
        return {"reachable": False, "status": None, "error": str(exc)}


def cyber_helpline_breach_report(
    incident_type: str = "general",
    summary: str = "",
    affected_systems: list[str] | None = None,
    suspected_compromise_time: str | None = None,
    fetch_guide: bool = False,
) -> dict[str, Any]:
    """Generate a secret-safe breach triage report and The Cyber Helpline intake guidance."""
    key = (incident_type or "general").strip().lower().replace("-", "_").replace(" ", "_")
    guide = _BREACH_GUIDES.get(key, _BREACH_GUIDES["general"])
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    systems = affected_systems or []

    guide_check = _fetch_public_page_title(guide["guide_url"]) if fetch_guide else None

    md_lines = [
        f"# Cyber Incident & Breach Report ({guide['label']})",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        f"- **Incident Category:** `{key}`",
        f"- **Suspected Compromise Time:** `{suspected_compromise_time or 'Unknown / investigating'}`",
        f"- **Affected Systems / Accounts:** {', '.join(systems) if systems else 'Not specified yet'}",
        "",
        "## Summary",
        summary.strip() or "(Describe what happened, indicators observed, and any suspicious URLs/senders.)",
        "",
        "## Immediate Containment Checklist",
    ]
    for idx, step in enumerate(guide["steps"], start=1):
        md_lines.append(f"{idx}. {step}")

    md_lines.extend([
        "",
        "## Official Reporting & Support Channels",
        f"- **The Cyber Helpline (Get Help / Triage):** {CYBER_HELPLINE_GETHELP}",
        f"- **Category Guide:** {guide['guide_url']}",
        f"- **All Cyber Helpline Guides:** {CYBER_HELPLINE_GUIDES}",
        "- **US FBI IC3 (if US-based):** https://www.ic3.gov/",
        "- **US CISA Incident Reporting:** https://www.cisa.gov/report",
        "",
        "> **Secret Hygiene Notice:** Never include raw passwords, live API keys, or private keys in submitted reports. Rotate compromised secrets immediately.",
    ])

    return {
        "generated_at_utc": now_utc,
        "incident_type": key,
        "label": guide["label"],
        "summary": summary.strip(),
        "affected_systems": systems,
        "suspected_compromise_time": suspected_compromise_time,
        "immediate_steps": guide["steps"],
        "helpline_urls": {
            "home": CYBER_HELPLINE_HOME,
            "get_help": CYBER_HELPLINE_GETHELP,
            "category_guide": guide["guide_url"],
            "guides_hub": CYBER_HELPLINE_GUIDES,
        },
        "guide_reachability": guide_check,
        "report_markdown": "\n".join(md_lines),
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evr-web-safety",
        description="EVR-Universe Link Shield (wheregoes.com), Covert Emoji (emoji.paulbutler.org), and Breach Report (thecyberhelpline.com).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wg = sub.add_parser("wheregoes", help="Trace a URL redirect chain via WhereGoes API or safe local HEAD fallback.")
    p_wg.add_argument("url", help="URL to inspect")
    p_wg.add_argument("--max-hops", type=int, default=12)
    p_wg.add_argument("--offline", action="store_true", help="Static URL safety check only (no network)")

    p_enc = sub.add_parser("emoji-encode", help="Encode a covert message inside an emoji (emoji.paulbutler.org).")
    p_enc.add_argument("message", help="Secret UTF-8 message to hide")
    p_enc.add_argument("--carrier", default="😊", help="Visible carrier emoji/character")

    p_dec = sub.add_parser("emoji-decode", help="Decode hidden Variation Selector messages from text.")
    p_dec.add_argument("text", help="Text/emoji string to inspect")

    p_br = sub.add_parser("breach-report", help="Generate a Cyber Helpline breach triage & incident report.")
    p_br.add_argument("--type", dest="incident_type", default="general", choices=sorted(_BREACH_GUIDES.keys()))
    p_br.add_argument("--summary", default="", help="Brief incident summary (no raw secrets)")
    p_br.add_argument("--affected", nargs="*", default=[], help="Affected hosts/accounts")
    p_br.add_argument("--time", dest="compromise_time", default=None, help="Suspected compromise timestamp")
    p_br.add_argument("--fetch-guide", action="store_true", help="Check live reachability of Cyber Helpline guide")
    p_br.add_argument("--markdown", action="store_true", help="Print Markdown report instead of JSON")

    args = parser.parse_args(argv)

    if args.cmd == "wheregoes":
        res = check_wheregoes(args.url, max_hops=args.max_hops, offline_static_only=args.offline)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["safe_to_open"] else 2

    if args.cmd == "emoji-encode":
        res = emoji_encode(args.message, carrier=args.carrier)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "emoji-decode":
        res = emoji_decode(args.text)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "breach-report":
        res = cyber_helpline_breach_report(
            incident_type=args.incident_type,
            summary=args.summary,
            affected_systems=args.affected,
            suspected_compromise_time=args.compromise_time,
            fetch_guide=args.fetch_guide,
        )
        if args.markdown:
            print(res["report_markdown"])
        else:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
