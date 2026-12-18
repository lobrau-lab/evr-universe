# EVR-Universal UAI Blueprint — Unified Adaptive Intelligence

Status: design for next build. Companion: `CODE_AUDIT_2026-12-18.md`.
One-line vision: **the server learns the user's routines into instant, verified, replayable
procedures; the LLM handles only what is genuinely new.** `/game` typed next week costs
zero tokens and zero model load — because last week, the server watched a verified
successful sequence, generalized it, and promoted it to a rule.

---

## 1. The UAI loop (the whole product in one diagram)

```
        ┌──────────────────────────────────────────────────────────────┐
        │                      UAI LOOP                                 │
        │                                                               │
  SERVE ──► SENSE ──► VERIFY ──► DISTILL ──► ROUTE ──► SERVE …          │
   ( tiers    (one      (real     (rules +     (cheapest     (next req  │
    T0–T3 )   store,     ground   macros +     sufficient    hits T0)   │
              1 ID fmt) truth)   samplers)    tier wins)                │
        └──────────────────────────────────────────────────────────────┘
```

Every request either (a) is answered by a distilled procedure instantly, or (b) goes to a
model, is sensed, is verified against ground truth, and *feeds distillation*. Usage literally
makes the server smarter — measurably: % of requests served at T0/T1 with verified outcomes
should climb week over week. That ratio is UAI's headline metric.

### Tiers

| Tier | Engine | Latency class | Examples |
|---|---|---|---|
| T0 | Rules + macros (distilled) | ~0 ms, no model | `/game`, "what's the weather spec" locked facts, known sequences |
| T1 | Small/native model (EVR-200M router, 9B MLX) | fast | classification, simple edits, parameter filling from fuzzy asks |
| T2 | Teacher MoE (35B-class MLX) | seconds | hard coding, reasoning, novel tool use |
| T3 | Escalation + verification pass | bounded | mutating/high-stakes tasks: generate → run tests → repair loop before "done" is claimed |

The LLM's job shrinks to *the blanks*: novel intent, parameter extraction, edge cases corpora
don't cover. Routines graduate out of the model entirely.

## 2. Self-growing rule/macro engine ("abstract array of ifs" — done safely)

This is your fastpath idea grown up. A macro is not a regex; it is a **verified procedure**:

```jsonc
{
  "id": "macro:open-game", "version": 3,
  "trigger": {"intent": "open_game", "examples": ["open game", "launch it"], "match": "fuzzy|exact"},
  "params": [ {"name":"title","source":"utterance|arg|default","required":true} ],
  "steps": [   // argv-form actions through the executor ONLY — never raw shell strings
    {"op":"app.launch","app":"${title}"},
    {"op":"app.focus","match":"window title contains ${title}"},
    {"op":"wait.for","condition":"process running ${title}","timeout_s":20}
  ],
  "preconditions": ["app installed or resolvable"],
  "confirm": "mutating",            // policy: prompt user / auto per settings
  "provenance": {"trace_ids":[…], "verified_outcomes": 3, "first_seen": "…", "last_used": "…"},
  "stats": {"hits": 41, "success_rate": 0.97, "total_tokens_saved": 812_400},
  "lifecycle": "candidate|shadow|verified|active|decayed|retired"
}
```

**Lifecycle (this is what the first build skipped):**

1. **Capture** — every verified multi-step Nova sequence is distilled into a *candidate*:
   trigger phrasing clustered, steps kept argv-form, variable parts slotted (app names, paths,
   numbers — detected from trace diffs across repeated runs, not guessed).
2. **Shadow** — candidate matches live requests but does *not* execute; server logs
   "would have fired macro X" alongside what the model actually did. Divergence = free eval.
3. **Verified** — ≥N shadow hits agree with the model's chosen path *and* the underlying
   traces had verified outcomes (tests passed / exit 0 / artifact created). Thresholds in settings.
4. **Active** — fires instantly, executor policy enforced, every execution re-sensed like any
   request. A failed execution demotes it; repeated failure retires it. Success rate decays
   with time since last verified success — rules rot if the world changes, and the stats show it.
5. **Parameter filling is the LLM's remaining job**: "open that racing game my brother likes"
   → T1 resolves `${title}` → T0 executes. Fuzzy ask, instant execution, no teacher call.

**Safety non-negotiables:** macros execute only through the existing confirm-gated executor;
mutating macros require policy allow (per-macro `confirm` level, user-editable); macro
store is signed/versioned JSON with provenance — any macro can be inspected, disabled, or
rolled back; captured traces are scrubbed (paths yes, file *contents* no) before distillation.
A macro learned from a poisoned trace (see prompt-injection via tool output) must pass the
same verifier gate as any outcome. No auto-promotion from unverified traces, ever.

**Generalization ladder** (each rung independent, gated by the same lifecycle):
literal command → parameterized macro → intent-level macro (fuzzy trigger via tiny embedding
model on ANE/CoreML — the `ane/` dir finally earns its keep) → composite macros (macro calling
macros). Shipping rung 1 well beats shipping rung 4 badly.

## 3. Model loading & inference — the "#1" bar

**Loader:** registration probes a manifest *without loading weights* — format, native ctx,
KV bytes/token (computed from config), memory estimate, capabilities (tools/vision/thinking/
embeddings), binary version + flag compatibility. Fail fast at registration with the reason.
After first load, replace estimates with *measured* RSS. Active ctx = min(model ctx,
what fits the RAM budget alongside weights + headroom) — computed, not marketed. 262k exists
only if the math allows it on 32 GB.

**Serving:** one supervised HTTP worker per format (oMLX/mlx-lm server, llama-server, Ollama
fallback; EVR stays cgo in evrd). evrd is the only component clients see. Workers are
process-group supervised: SIGTERM → grace → SIGKILL, restart with backoff, health state
(resident | loading | dead) reported honestly. evrd never holds a model lock across a
subprocess pipe again.

**Hot path:** session-pinned KV slot, frozen byte-stable system+tools prefix per session,
per-turn content in the suffix, real SSE streaming with end-to-end cancellation, bounded
admission queue with fast reject. Optional later, measured first: speculative decoding
(EVR-200M draft → teacher verify) and predictive preload (idle + plugged-in + thermal
headroom → warm the likely-next model in background; wrong guesses cost only idle cycles).

**Router:** per (task-class × model) Wilson accuracy + latency from the outcome store;
learned sampler defaults per class (temp/top_p) applied when the client doesn't specify.
Utility = accuracy subject to caller's latency budget. Cold-start priors from the golden set.

## 4. Telemetry — one store or it didn't happen

Single append log (JSONL with rotation, or SQLite WAL — pick one, evrd-wide), one ID format
(uuid4-hex), agent-namespaced sessions. Per request: tier, model, TTFT/ITL, prefill tok/s,
cached fraction, queue vs inference split, sampler used, tool calls (names + outcome, args
hashed), macro/rule fired (shadow or active), verifier verdict. Hardware sampled at 5 s
(powermetrics sidecar) and timestamp-joined; anything estimated is labelled `est` in the
schema itself. Retention + scrubbing defined before collection scales. Nova stops keeping a
parallel universe: one emitter library, evrd is the store, Nova reads aggregates back.
Ground truth sources, in priority order: test runs, exit codes, artifact hashes, then
user `/good`/`/bad`. Model self-report is never ground truth.

## 5. Keep / Should-have-done / Absolutely-not / Must

**Keep (did right):** Go gateway core · executor confirm/symlink safety · outcome verifier
strictness (mutating→verifier→artifact intersection) · chain-rule/Wilson math · fastpath
concept · discover-providers idea · sandbox-exec verifier · EVR cgo in-process path.

**Should have done (ideal):** golden eval set before any learning · benchmark gate vs Ollama
before generalizing · token scopes · measured-not-declared residency · session affinity from
day one · capability probe at registration · tests at format boundaries first.

**Absolutely will not do again:** subprocess JSON-lines on the hot path · fake streaming ·
metrics nobody reads · unlabeled fabricated numbers · stacked multiplicative caps ·
hand-maintained triple config · committed binaries · client-asserted "verified" ·
auto-promotion from unverified traces · dead code that implies capability · building tier
N+1 before tier N passes its gate.

**Must do to be #1:** same-model overhead <10% vs the native runtime (measured) · turn-2+
cached-token reuse >90% · verified-outcome coverage on mutating tasks · % requests at T0/T1
climbing · honest hardware numbers · every capability in the manifest probe-verified ·
crash of any worker degrades to "model unavailable," never hangs the gateway.

## 6. Build order

| Phase | Build | Kill gate (must hit to proceed) |
|---|---|---|
| 0 | Golden set (scrubbed from interactions, ~100 prompts) + bench harness vs Ollama direct; fix fallback `break`, fragment accumulation, 2 failing cache tests | Harness runs same-model evrd-vs-direct within 10% TTFT/tok-s; suite green |
| 1 | HTTP-backend serving (oMLX/mlx-lm, llama-server), session KV, frozen prefix, real SSE + cancellation, token scopes | Live 2-turn session: cached fraction >90%; disconnect frees slot <1 s; tool-call accuracy = direct-backend baseline |
| 2 | Loader manifests + measured RSS + KV-budget ctx; supervised workers w/ health states; trimmed provider set that fits 24 GB | Switch models ×10: zero hangs, zero orphans (`ps` clean), load times in metrics |
| 3 | Nova as producer: verifier events, uuid trace IDs, outcomes+scores POSTed; one telemetry store; HUD fixes + est. labels | outcomes.jsonl grows with real traffic; `ComputeVerifiedOutcome` returns non-nil on real tasks |
| 4 | Macro engine rungs 1–2 (literal + parameterized), shadow mode, executor-gated execution | `/game`-class macro: shadow agreement >90% over ≥20 hits before activation; zero unverified activations |
| 5 | Tiered router + learned samplers + score-gated promotion/fallback/UMECP | Hard tasks reach T2, easy stay T1; accuracy/sec beats always-T2 on golden set |
| 6 | Fuzzy macro triggers (ANE embeddings), composite macros, predictive preload | Fuzzy macro precision ≥ literal on held-out phrasings; preload never delays foreground |
| 7 | Speculative decoding trial; powermetrics real power; nightly distillation report (rules proposed/retired, drift alarms) | Draft acceptance measured >50% before keeping; watts labelled measured only when sampled |

Sequencing rule: a phase's gate failing means fix *that* phase — generalizing around a
broken core is how the first build went wrong.

## 7. Open questions to decide in Phase 0

- oMLX vs stock mlx-lm server: does its prompt cache expose per-session slots? (Phase 1 gate
  answers this; fallback = small custom MLX runner.)
- Macro execution defaults: which op classes auto-run vs confirm? (Start: launch/focus/read
  auto; write/delete/exec confirm.)
- Retention: how long do full interactions live before scrub-or-delete?
- Is "one active generation" a permanent non-goal? (Recommended: yes, written down.)

*Shortcut: Phase 4 macros store argv-form steps, not free-form scripts — ceiling is
procedures expressible as executor ops; upgrade path is a sandboxed step DSL when real
macros hit the ceiling. Named now so nobody "just adds shell" later.*
