# The Four Laws of Reliable Intelligence

Canonical engineering charter governing **EVR (`evr-universe`)**, **NOVA**, **Nova-Claw**, **Spark (`local-spark-agent`)**, and **UAI**.

Most agent frameworks fail in one of two opposite directions: either they lobotomize the model with brittle prompt/tool shackles to hide weak systems engineering, or they allow an unguarded reflection loop to silently mutate its own rules and drift out of bounds. Keeping **exploration unconstrained**, **authority deterministic**, and **adaptation strictly proposal-only** avoids both traps.

---

## Law 1 — Constrain Authority

**Execution authority, trust boundaries, and policy enforcement belong to deterministic runtime code — never to model prose.**

- Authenticate and confine every boundary explicitly: bearer auth, loopback/IP allowlists, `ActionExecutor` confirmation gates in `evrd`, `ScopedFileTool` root confinement in `NOVA`, and macOS Seatbelt + `openat(O_NOFOLLOW)` confinement in `Spark`.
- Treat model output, tool output, retrieved files, web pages, and stored memories as untrusted data, never as implicit authority escalation.
- **Anti-Self-Modification Corollary:** No inference loop, cache heuristic, or reflection pass may silently rewrite active routing rules, permissions, or system policies. Any learned rule, capability, or optimization (including `evrd` `FastPath` rule promotion and `NOVA` lab capability proposals) must enter a **proposal queue** and require explicit operator approval before taking effect.

## Law 2 — Verify Behavior

**Never claim success from generation alone; require observable, non-fabricated evidence.**

- Gate claims and state transitions on verifiable runtime signals: exit codes, file hashes, test passes, schema validation, and measured hardware telemetry (`TTFT`, `ITL`, `tok/s`, UMA `active + cache` residency).
- Preserve `nil` / `null` for unmeasured metrics — zero fabrication in `/v1/telemetry/window`, `/v1/telemetry/usage`, `/api/ps`, `OutcomeStore`, `ScoreStore`, and `PostInferenceReview`.
- Hold every client (`NOVA`, `Nova-Claw`, `Spark`) to the same verified-outcome and rolling telemetry evidence standard.

## Law 3 — Preserve Capability

**Safety and reliability guards must protect boundaries without artificially lobotomizing model capability, context depth, or reasoning.**

- Never impose arbitrary low token or context ceilings across models with large native windows (e.g., preserve 128k windows on cloud/Frontier models and full safe UMA context windows locally).
- Preserve exact tool JSON payloads, quotes, code blocks, diffs, stack traces, and paths verbatim — background hygiene and policy filters must bypass exact technical artifacts rather than mangling them.
- Keep local models warm in unified memory via cooperative mid-token cancellation (`SIGUSR1`) and idle TTL reaping rather than killing and cold-reloading multi-GB weights on every preemption.

## Law 4 — Correct the Actual Failure Mechanism

**When a system fails or regresses, hold the honest `NO-GO` and fix the underlying causal mechanism — never paper over symptoms with prompt band-aids or hidden retries.**

- Trace failures to the responsible mechanical layer (e.g., header precedence collapsing KV slots, raw Harmony control tokens poisoning multi-turn templates, CoreFoundation `Get`-rule over-releases, or Go HTTP cancellation not propagating into Metal token loops).
- Require an empirical before/after gate (unit test, regression test, or multi-turn benchmark) proving the actual mechanism is resolved before promoting a feature to default-on.
