# PSYCHO CONTROL — Master Implementation Specification

**Status:** Draft Architecture & Implementation Spec (Mapped to Existing 4-Repo Sovereign Stack)  
**Governing Charter:** `docs/FOUR_LAWS.md`, `genesis/GENESIS_000.md`, `SOUL.md`  
**Financial Ceiling:** \$250/month aggregate MVP spending limit (enforced in deterministic control plane; zero unlimited autonomous spend)  
**Prerequisite Closure:** Stage 5 (`PEPStore`/CAS), Stage 6 (`GEX/1.0` Scheduler + GEX-6E Closure), Stage 7 (`AEGIS` Guard & Watchdog)

---

## 1. Architectural Principle

**One control plane, multiple intelligence providers, three independent local machines, zero fabricated metrics.**

PSYCHO CONTROL is not a rewrite of `evr-universe`, `Nova-Claw`, `NOVA`, or `local-spark-agent`. It is the unified provider registry, budget governor, cost-aware router, multi-machine job fabric, and operator dashboard layered directly onto the verified `evrd` + `PEP/1.0` + `GEX/1.0` + `AEGIS` kernel.

---

## 2. Repository Ownership Matrix

| Repository | Owned Responsibility | Authoritative Interfaces |
|---|---|---|
| **`evr-universe`** | **Control Plane & Evidence Authority**: `evrd` HTTP gateway (`127.0.0.1:8080`), provider adapters (OpenRouter, Gemini, Grok, MLX, llama.cpp, Ollama), `NumOpsSnapshot` cost/telemetry ledger, `PEPStore` SQLite WAL + CAS, `GEX/1.0` scheduler, `AEGIS` guard & `aegis-watchdog`. | `server/providers.go`, `server/router.go`, `server/numops.go`, `genesis/`, `aegis/` |
| **`Nova-Claw`** | **Autonomous Task Orchestrator & Creative/Dev Pipelines**: Multi-step task execution, `StaticDecisionRouter` (P0 zero-token shortcuts), voice/Whisper, Desktop notes & research reports, creative production pipeline orchestration (ACE Studio / Runway / DaVinci Resolve prep). | `core/static_router.py`, `nova.py`, `skills/` |
| **`NOVA` (`NOVA-SWIFT` + `NOVA-RUNTIME`)** | **Operator Cockpit & Bounded Autonomous Console**: Native Swift 6 CLI/HUD (`/stats`, `/ps`, `/usage`, `/config`, `/bench`, `/autonomous`, `/squarespace`, `/skills`), Google Antigravity SDK `/autonomous` bridge, local options & lookup HUDs. | `NOVA-SWIFT/Sources/NovaApp/`, `NOVA-RUNTIME/runtime/autonomous.py` |
| **`local-spark-agent`** | **Confined Execution & Sandbox Boundary**: macOS Seatbelt `(version 1)` profile, `O_NOFOLLOW` descriptor-relative `PathSandbox`, allowlisted command execution, process-group `killpg` isolation, 31 KiB metadata-only tool telemetry. | `src/sandbox_cmd.rs`, `src/main.rs` |

---

## 3. Three-Computer Compute Topology (Non-Pooled, Tailscale-Connected)

The three machines do **not** form one unified GPU memory pool. They share queues, APIs, CAS artifacts, and task dispatch over **Tailscale** (never exposed publicly), with strict per-node admission budgets:

| Node ID | Hardware | Memory / VRAM Ceiling | Primary Workload Class |
|---|---|---|---|
| `node-m5-air` | Apple M5 MacBook Air | **32 GB UMA** (safe governor ceiling `26,752 MB`, `3,225.6 MB` reserve) | Primary `evrd` control plane, MLX local inference (`evr-qwen`, `gpt-oss:20b`, Gemma 4), `NOVA-SWIFT` cockpit, `GEX` coordinator, lightweight agents |
| `node-rtx-5070` | Desktop + NVIDIA RTX 5070 | **12 GB VRAM** (strict single/dual resident GPU slot) | CUDA inference (`llama.cpp`/vLLM/Ollama), parallel evals, image/video pre-processing, GPU-intensive worker jobs |
| `node-hp-slim` | HP Slim Desktop | **32 GB RAM** (CPU-only) | Always-on background services, indexing, CAS mirror/backup, non-GPU automation workers, subscription/billing ledger polling |

**Admission Rule:** `evrd` tracks each node's residency and queue depth separately in `NumOpsSnapshot`. Foreground interactive TTFT on `node-m5-air` preempts background jobs via cooperative cancellation (`SIGUSR1`).

---

## 4. Subscription vs. API Billing Boundary & OpenRouter Adapter Plan

### 4.1 Hard Accounting Separation
Consumer subscriptions and programmable API credits are tracked in **two separate tables/views** and are never conflated:
- **Subscription Inventory (`~/.evr/subscriptions.json` — manual/operator-maintained):** Tracks fixed monthly/annual plans, renewal dates, and observed qualitative utilization (e.g., Phase 1: ChatGPT Pro \$100 + Claude Pro \$20 = \$120/mo). Never treated as programmable gateway quota.
- **Metered API Ledger (`evrd` `NumOpsSnapshot.Cost` + `PEPStore`):** Tracks exact per-request input/output/cached tokens and dollar spend across OpenRouter, Gemini API, xAI, etc., enforcing hard monthly and per-project spending caps (Phase 1 OpenRouter cap: \$15/mo; total aggregate ceiling: \$250/mo).

### 4.2 OpenRouter Adapter in `evr-universe`
`evr-universe/server/providers.go` already supports `kind: "openai-compatible"` with server-side `api_key_env`. Adding first-class OpenRouter support requires a thin, zero-dependency extension:

```json
{
  "id": "openrouter/auto-coding",
  "kind": "openrouter",
  "base_url": "https://openrouter.ai/api/v1",
  "model": "anthropic/claude-sonnet-4",
  "api_key_env": "OPENROUTER_API_KEY",
  "extra_headers": {
    "HTTP-Referer": "https://evr-universe.local",
    "X-Title": "EVR-Universe PSYCHO CONTROL"
  },
  "budget_cap_usd_monthly": 15.0,
  "fallback_models": ["openai/gpt-4.1-mini", "google/gemini-2.5-flash"],
  "timeout_seconds": 180
}
```

- **Key Safety:** `OPENROUTER_API_KEY` stays strictly in process env; `/v1/models` and `/v1/config` never return it.
- **Cost & Null Honesty (`DS-004`):** Parse OpenRouter `usage` + `cost` fields when returned; store `null` (never `0`) when a provider omits cost or latency.
- **Hard Spend Circuit Breaker:** Before dispatching any metered cloud request, `evrd` checks `monthly_spend_usd < budget_cap_usd_monthly`. When exceeded, `evrd` fails closed (`HTTP 402` / `budget_cap_exceeded`) or falls back to local `node-m5-air` / `node-rtx-5070` if permitted by task policy.

---

## 5. Psycho Compute Optimization Engine (Tiered Router)

Every incoming task is classified into a tier (`P0`–`P3`) and scored by the cost-aware objective:

$$J = \alpha C + \beta L + \gamma E + \delta R$$

subject to capability, security (`AEGIS`), and monthly budget constraints, where:
- $C$ = expected monetary cost (including expected retry cost: $C_{\text{eff}} = C_{\text{call}} \cdot (1 + \mathbb{E}[\text{retries}])$)
- $L$ = expected latency (tracked separately for deterministic P0, warm local P1, cold load, and frontier reasoning P2/P3)
- $E$ = calibrated error risk (measured from historical `VerifiedOutcome` in `PEPStore` / `ScoreStore`)
- $R$ = hardware residency/contention cost (UMA MB on M5, VRAM MB on RTX 5070)

| Tier | Workload Class | Default Route | Escalation / Fallback |
|---|---|---|---|
| **P0** | Greetings, status, arithmetic, static rules, fastText classification, schema validation | Zero-token deterministic (`StaticDecisionRouter`, `evr/fasttext_bridge.py`, `evr/router.py`) | Never escalates unless unclassified |
| **P1** | Routine Python/Go/Swift edits, summaries, drafts, local tool runs | Local warm models on `node-m5-air` (MLX) or `node-rtx-5070` (CUDA) | Escalate to P2 if verifier fails twice |
| **P2** | Complex architecture, multi-file refactors, long-context analysis | Frontier API via `openrouter` or direct `gemini` / `openai` (within budget cap) | Fallback to secondary provider on 429/5xx |
| **P3** | Independent code review, security audit, acceptance verification | **Distinct** provider from the generator (generator ≠ verifier invariant) | Fail closed (`NO-GO`) if independent verifier unavailable |

---

## 6. PSYCHO CONTROL Dashboard Modules (Unified Command Center)

Exposed as a read-first control plane on `evrd` (`GET /v1/psycho/snapshot`, gated by Bearer auth on loopback/Tailscale) and surfaced in `NOVA-SWIFT` (`/stats`, `/ps`, `/usage`, `/budget`) and optional local web UI:

1. **Provider Registry & Health**: Configured local + cloud backends, auth status (`set`/`unset`), circuit-breaker state.
2. **Subscription Inventory**: Fixed plans, renewal dates, monthly total vs. \$250 MVP ceiling.
3. **Metered API Expenditure**: Per-provider & per-project USD spend, token counts, remaining budget headroom.
4. **3-Node Hardware Telemetry**: `node-m5-air` UMA, `node-rtx-5070` VRAM, `node-hp-slim` RAM/CPU (`null` when sensor unavailable).
5. **GEX Queue & Residency**: Active graphs, running attempts, lease health, resident models.
6. **AEGIS Authority & Audit**: Active grants, pending approvals, watchdog health (`~/.evr/aegis.sock`), recent denials.
7. **Verification & Outcome Ledger**: Rolling pass rates, retry ratios, provider quality-per-dollar scores.
8. **Creative & Business Pipeline**: ACE Studio / Runway / DaVinci Resolve job status, Squarespace store metrics (`/squarespace`), revenue vs. infra cost.

---

## 7. Phased Build Order & Acceptance Gates (90-Day Roadmap)

| Phase | Days | Scope | Acceptance Gate |
|---|---|---|---|
| **Gate 0 (Assurance)** | Days 1–7 | Close remaining AEGIS assurance (external `SIGKILL` watchdog/coordinator test, Unix socket peer auth, live macOS Seatbelt test) + baseline subscription inventory (`<= $250/mo`) | `go test -race ./aegis/... ./genesis/...` + live Seatbelt & external-process rollback pass |
| **Gate 1 (Unified Infra)** | Days 8–21 | OpenRouter provider adapter + monthly USD circuit breaker + Tailscale node registry (`node-m5-air`, `node-rtx-5070`, `node-hp-slim`) + `NumOpsSnapshot` cost split | Budget cap blocks overspend (`HTTP 402`), zero secret leaks in `/v1/models` & `/v1/config`, multi-node health verified |
| **Gate 2 (FLASH P0–P3)** | Days 22–35 | Authorize & implement `seed-003-flash-inference`: P0–P3 complexity router, `J = αC + βL + γE + δR` scorer, M5 UMA vs RTX 5070 VRAM admission controller, benchmark ledger | Reproducible local-vs-frontier eval report; foreground TTFT degradation `< 5%` |
| **Gate 3 (Dev Factory)** | Days 36–50 | Generator ≠ Verifier workflow (e.g., Codex/local builds → independent Claude/Gemini reviews → `evrd`/Spark verifies → `PEPStore` records provenance) | End-to-end GEX graph runs with independent verifier gate and full Engineering Provenance manifest |
| **Gate 4 (Creative & Biz)** | Days 51–90 | Creative templates (ACE Studio → Runway → DaVinci Resolve → DistroKid), Squarespace store/product telemetry, PSYCHO CONTROL dashboard, revenue-vs-cost ledger | Measured utilization justifies every retained subscription; total spend remains within approved ceiling |
