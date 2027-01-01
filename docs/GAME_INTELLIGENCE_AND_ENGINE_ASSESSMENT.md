# Stage 0 & Stage 1 Integration Assessment: NOVA Game Intelligence & EVR-Universe C17 Engine

**Date:** 2027-01-01  
**Status:** Stage 0 Complete · Stage 1 Architecture Proposed (Awaiting Review Before Stage 2/3 Implementation)  
**Governing Principle:** *BUILD. VERIFY. MEASURE. EVOLVE.*

---

## 1. Stage 0 — Repository Audit (Verified Ground Truth)

### Git State & Toolchains
| Repository | Branch | HEAD | Working Tree |
| --- | --- | --- | --- |
| `/Users/tk/projects/NOVA` | `main` | `9cf0a4a` | Clean (`origin/main` synced) |
| `/Users/tk/projects/evr-universe` | `main` | `627fbcd` | 4 uncommitted `EVR-P1-1` files (`docs/EVRD_IMPLEMENTATION_CHECKLIST.md`, `server/router.go`, `server/reliability_test.go`, `server/scheduler_p1_test.go`) |

**Host Toolchains (Apple M5, `darwin/arm64`):**
- **C17 / Native:** `Apple clang 21.0.0` (C17, ARM NEON SIMD, Metal available)
- **Swift:** `Swift 6.4.4` (`NOVA-SWIFT`, macOS 15+, Swift Testing + XCTest)
- **Go:** `go1.27.5 darwin/arm64` (`evr-universe/go.mod` pure stdlib, zero external Go deps)

### Existing Reusable Assets (Avoid Duplication)
- **In `NOVA`:**
  - `NOVA-SWIFT/Sources/GenesisCore/`: `SeededRNG` (SplitMix64), `GameProtocol`, `GeneticCompatibility`, `ArcadeSaveStore` (atomic JSON saves), and 8 deterministic grid simulations.
  - `NOVA-SWIFT/Sources/GenesisArcade/`: Native macOS SwiftUI + SpriteKit viewer (`nova-arcade`).
  - `NOVA-AUDIO-FABRIC/`: Typed audio routing API + native Swift CoreAudio bridge.
- **In `evr-universe`:**
  - `genesis/`: PEP/1.0 SQLite WAL event store, SHA-256 CAS, deterministic replay & recovery.
  - `aegis/`: Deterministic capability/policy authority boundary.
  - `evr/Makefile` + `evr/evr_api.h` + `evr/shaders.metal`: Proven zero-dep native build pattern on macOS ARM64.
  - `server/`: `evrd` inference gateway — **must remain strictly independent of `engine/`**.

### Architectural Conflicts & Guardrails
1. **No `evrd` bloat:** `evr-universe/engine/` must be a standalone C17 subsystem with its own `Makefile` and unit-test binary; `server/evrd` must never import or link game-engine rendering/physics code.
2. **No `NovaApp` CLI bloat:** NOVA's game-logic intelligence belongs in a dedicated Swift library target (`GameIntelligence`) inside `NOVA-SWIFT`, cleanly separated from `NovaApp` and `GenesisCore`.
3. **Zero external mandatory dependencies:** Both `GameIntelligence` (Swift stdlib) and `evr-universe/engine/` (portable C17 stdlib, optional ARM NEON behind `#if defined(__ARM_NEON)`) require zero third-party packages.
4. **Telemetry & Reproducibility:** Every simulation step and trace record keeps missing metrics `null` (never fabricated `0`), uses explicit 64-bit deterministic seeds, and marks any temporary simplifications with `// SHORTCUT:`.

---

## 2. Stage 1 — Target Module Boundaries & Shared Contracts

### Part A — NOVA (`NOVA-SWIFT/Sources/GameIntelligence/`)
Dedicated Swift 6 library target focused on **reasoning, planning, and directing game logic** (not re-implementing Unity/Unreal/Godot):

| Module | Ownership & Initial Scope (Stage 2) |
| --- | --- |
| `GameMathContracts.swift` | Shared canonical types (`Vec2`, `Vec3`, `AABB`, `FixedTick`, `EntityID`, `SimulationTrace`) matching EVR C17 ABI/JSON schema |
| `Pathfinding.swift` | Deterministic `BFS`, `DFS`, `Dijkstra`, and `A*` over grid/nav-graph abstractions with step-budget & trace output |
| `BehaviorEngine.swift` | Finite-State Machines (`FSM`), Behavior Trees (`Sequence`, `Selector`, `Condition`, `Action`), Utility AI scorer, and minimal `GOAP` planner |
| `GameStateAndRules.swift` | Immutable/replayable `WorldState`, rule constraint validator, and deterministic simulation test harness |
| `EngineAdapters.swift` | Structured knowledge & adapter specs for external ecosystems (**Unity**, **Unreal Engine**, **Godot**, **raylib**, **VRChat**) — clearly distinguishing native NOVA reasoning from external engine APIs |

### Part B — EVR-Universe (`evr-universe/engine/`)
Modular, zero-dependency **C17** engine foundation (`clang -std=c17 -Wall -Wextra -Werror`) structured cleanly for future SIMD/NEON/Metal backends without turning `evrd` into a game engine:

```
evr-universe/engine/
├── Makefile                    # Builds libevr_engine.a + C17 test runner (zero external deps)
├── include/evr_engine/
│   ├── core.h                  # Lifecycle, fixed-timestep loop, error codes, version
│   ├── memory.h                # Arena allocator (deterministic, zero-leak scratch/frame pools)
│   ├── math.h                  # Vec2/Vec3/Vec4/Mat4, AABB, scalar C17 + optional ARM NEON path
│   ├── ecs.h                   # Sparse-set Entity Component System (deterministic iteration order)
│   ├── simulation.h            # Seeded SplitMix64 RNG, fixed-step world tick, collision/physics step
│   └── telemetry.h             # Frame/tick timing, nullable metrics JSONL trace & replay hash (FNV-1a/SHA-256)
├── src/                        # Portable C17 implementations
└── tests/                      # Standalone C17 verification suite (`make test`)
```

**Backend Evaluation Summary:**
- **Stage 3 Baseline:** Portable scalar **C17** (100% deterministic across macOS ARM64 & Linux ARM64 Podman container).
- **Optional Acceleration (Stage 4+):** Guarded **ARM NEON** (`#if defined(__ARM_NEON)`) for `math` vector batches, **Software Rasterizer / Headless Sim** for deterministic CI verification, and future **Metal/Vulkan** behind a clean `render_backend_vtable` (never mandatory).

### Part C — Shared NOVA ↔ EVR Contract (JSON / NDJSON Trace & Seed Schema)
Both Swift (`GameIntelligence`) and C17 (`evr_engine`) share an explicit, versioned interchange format (`evr_sim_trace/v1`):
- `seed` (`uint64`), `tick` (`uint64`), `fixed_dt_sec` (`double`)
- `entities`: `[{ "id": uint32, "pos": [x, y, z], "vel": [vx, vy, vz], "state": "..." }]`
- `decisions`: `[{ "entity_id": uint32, "planner": "bt|fsm|astar|goap", "action": "...", "score": double|null }]`
- `telemetry`: `{ "step_us": double|null, "memory_used_bytes": uint64|null, "state_hash": "hex" }` (missing fields strictly `null`, never `0`).

---

## 3. Recommended Execution Sequence (Ready on Approval)

1. **Commit `EVR-P1-1` cleanly** in `evr-universe` first so `engine/` starts from a clean working tree.
2. **P1 (Shared Contracts):** Lock `evr_sim_trace/v1` schema (`evr-universe/docs/schemas/EVR_SIM_TRACE_V1.schema.json`).
3. **P2 (NOVA `GameIntelligence`):** Implement `Pathfinding` (`BFS`/`DFS`/`Dijkstra`/`A*`), `BehaviorEngine` (`FSM`, Behavior Trees, Utility AI, `GOAP`), and `EngineAdapters` (Unity/Unreal/Godot/raylib/VRChat specs) with Swift unit tests.
4. **P3–P4 (EVR `engine/` C17):** Implement `core`, `memory` (arena), `math` (scalar + NEON-ready), `ecs` (sparse-set), `simulation` (fixed-step physics + AABB collision), and `telemetry` (nullable JSONL trace + deterministic replay hash) with `make test`.
5. **P6 (Cross-Project Verification):** Run a deterministic cross-repo test where NOVA plans an A* + Behavior Tree action sequence, EVR C17 executes the fixed-step simulation, and both verify identical `state_hash` across replays.
