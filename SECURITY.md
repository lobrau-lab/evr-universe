# Security Policy

## Supported Versions

Security updates are currently provided for the following versions of **EVR-Universe (`evrd`)** (`lobrau-lab/evr-universe`):

| Version | Supported          |
| ------- | ------------------ |
| `main` (current) | :white_check_mark: |
| Older commits / archived branches | :x: |

## Security Scope

Reports are especially welcome for issues affecting EVR-Universe's authentication, telemetry, and execution boundaries, including:

- **Authentication & network exposure**: Bearer token validation bypasses (`ConstantTimeCompare`), loose `~/.evr/auth_token` handling, CORS origin-check bypasses, or unintended exposure beyond loopback/UDS.
- **Telemetry & content-vault privacy**: unauthorized access to `?include_content=1` on `/v1/telemetry/traces/{trace_id}`, raw tool output bypassing metadata-only `tool.completed` validation (`422` set-intersection rejection), pre-write secret redaction bypasses, or `owner_scope` isolation leaks.
- **Outcome & evidence integrity**: `POST /v1/telemetry/outcomes` idempotency/conflict (`409`/`422`) bypasses, `VerifiedOutcome` spoofing, or `outcomes.jsonl` persistence corruption.
- **Provider & action execution**: `ActionExecutor` workspace escapes, unsafe subprocess handling in MLX/GGUF/ANE adapters, or UMECP control-plane gate bypasses.

**Out of scope:** vulnerabilities in upstream model weights, third-party Go/Python dependencies (report upstream unless misused here), or attacks requiring existing local shell access as the host user.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, pull requests, or discussions.**

Report vulnerabilities privately using either:

1. **GitHub Private Vulnerability Reporting** (preferred): Open a draft advisory under **Security → Advisories → Report a vulnerability** in `lobrau-lab/evr-universe`.
2. **Email**: Send details to **lordlobrau@gmail.com** with the subject line `[SECURITY] evr-universe: <short summary>`.

### What to Include

- Affected commit SHA (`git rev-parse --short HEAD`), Go/Python versions, and host OS.
- Clear reproduction steps, HTTP request/payload (redacted of personal secrets), or failing test case.
- Expected vs. actual behavior and potential impact.

### Response & Disclosure Process

- **Acknowledgment:** Initial response**.
- **Triage & Updates:** Acceptance/decline confirmation and remediation plan**, with updates at least until resolved.
- **Accepted Reports:** A fix and regression test will be developed privately and released on `main`. Credit will be given in the advisory/release notes unless you prefer to remain anonymous.
- **Declined Reports:** Out-of-scope or non-reproducible reports will receive a brief technical explanation before closing.
- **Coordinated Disclosure:** Please allow reasonable time for a patch to be verified and released before public disclosure.
