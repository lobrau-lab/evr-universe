#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVR_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
NOVA_ROOT="${NOVA_ROOT:-$(cd "${EVR_ROOT}/../NOVA" && pwd)}"
NOVA_SWIFT_DIR="${NOVA_ROOT}/NOVA-SWIFT"
OUT_DIR="${1:-${EVR_ROOT}/artifacts/stage10}"

echo "============================================================"
echo "  EVR + NOVA — Stage 10 Reliability Pilot (One-Command Demo)"
echo "============================================================"

# 1. Prerequisite checks
for cmd in cc make swift git python3; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[FAIL] Missing prerequisite: ${cmd}" >&2
    exit 1
  fi
done
if [[ ! -d "${NOVA_SWIFT_DIR}" ]]; then
  echo "[FAIL] NOVA-SWIFT not found at ${NOVA_SWIFT_DIR}" >&2
  exit 1
fi

# 2. Verify repository revisions
EVR_SHA="$(git -C "${EVR_ROOT}" rev-parse --short HEAD)"
NOVA_SHA="$(git -C "${NOVA_ROOT}" rev-parse --short HEAD)"
echo "[INFO] evr-universe revision : ${EVR_SHA}"
echo "[INFO] NOVA revision         : ${NOVA_SHA}"
echo "[INFO] Output directory      : ${OUT_DIR}"

# 3. Build & test C17 engine (preserves baseline 840640afb6fcf1f1)
echo ""
echo "--- [1/5] Building & verifying C17 engine (5 suites) ---"
make -C "${EVR_ROOT}/engine" clean test

# 4. Build & test Swift 6 GameIntelligence + GameEngineBridge
echo ""
echo "--- [2/5] Building & verifying Swift 6 integration (11 tests) ---"
export CLANG_MODULE_CACHE_PATH="${CLANG_MODULE_CACHE_PATH:-/tmp/swift-clang-cache}"
export SWIFTPM_MODULECACHE_OVERRIDE="${SWIFTPM_MODULECACHE_OVERRIDE:-/tmp/swift-mod-cache}"
export TMPDIR="${TMPDIR:-/tmp}"

swift test --package-path "${NOVA_SWIFT_DIR}" --disable-sandbox \
  --filter "GameIntelligenceTests|GameEngineBridgeTests"

# 5. Build stage10-pilot executable
echo ""
echo "--- [3/5] Building stage10-pilot runner ---"
swift build --package-path "${NOVA_SWIFT_DIR}" --disable-sandbox --product stage10-pilot
PILOT_BIN="$(swift build --package-path "${NOVA_SWIFT_DIR}" --disable-sandbox --show-bin-path)/stage10-pilot"

# 6. Execute pilot + independent repeated-run verification
echo ""
echo "--- [4/5] Running Stage 10 scenarios & exporting evidence ---"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"
"${PILOT_BIN}" --out "${OUT_DIR}" --evr-sha "${EVR_SHA}" --nova-sha "${NOVA_SHA}"

REPEAT_DIR="$(mktemp -d /tmp/stage10_repeat.XXXXXX)"
trap 'rm -rf "${REPEAT_DIR}"' EXIT
"${PILOT_BIN}" --out "${REPEAT_DIR}" --evr-sha "${EVR_SHA}" --nova-sha "${NOVA_SHA}" >/dev/null

# 7. Cross-check repeated runs & validate exported schemas
echo ""
echo "--- [5/5] Validating exported schemas & repeated-run determinism ---"
python3 - "${OUT_DIR}" "${REPEAT_DIR}" <<'PY'
import json, pathlib, sys

out_dir = pathlib.Path(sys.argv[1])
rep_dir = pathlib.Path(sys.argv[2])

required = [
    "evr_sim_trace.json",
    "action_ledger.json",
    "replay_report.json",
    "reliability_report.json",
    "verification_report.md",
    "manifest.json",
]
for name in required:
    p = out_dir / name
    assert p.is_file() and p.stat().st_size > 0, f"Missing or empty artifact: {name}"

# Repeated-run byte-for-byte determinism check on deterministic evidence files
for det_file in ("evr_sim_trace.json", "action_ledger.json", "replay_report.json"):
    b1 = (out_dir / det_file).read_bytes()
    b2 = (rep_dir / det_file).read_bytes()
    assert b1 == b2, f"Non-deterministic diff across repeated runs in {det_file}"

trace = json.loads((out_dir / "evr_sim_trace.json").read_text())
assert isinstance(trace, list) and len(trace) > 0
for frame in trace:
    assert frame["schema_version"] == "evr_sim_trace/v1"
    assert "state_hash" in frame["telemetry"]
    assert frame["telemetry"].get("step_us") is None
    assert frame["telemetry"].get("memory_used_bytes") is None

replay = json.loads((out_dir / "replay_report.json").read_text())
assert replay["baseline_fixture_actual"] == "840640afb6fcf1f1"
assert replay["baseline_fixture_passed"] is True
assert replay["replay_verified"] is True

rel = json.loads((out_dir / "reliability_report.json").read_text())
assert rel["all_scenarios_passed"] is True
assert len(rel["scenarios"]) >= 4
assert rel.get("unmeasured_power_watts") is None
assert rel.get("unmeasured_memory_bytes") is None

manifest = json.loads((out_dir / "manifest.json").read_text())
assert manifest["trace_schema_version"] == "evr_sim_trace/v1"
assert len(manifest["files"]) == 5

print("[PASS] Schema validation & repeated-run byte-for-byte determinism verified.")
print(f"[PASS] Baseline fixture : {replay['baseline_fixture_actual']}")
print(f"[PASS] World hash       : {replay['run1_world_hash']}")
print(f"[PASS] Action ledger    : {replay['run1_ledger_hash']}")
PY

echo ""
echo "============================================================"
echo "  STAGE 10 RELIABILITY PILOT: ALL CHECKS PASSED"
echo "  Artifacts: ${OUT_DIR}"
echo "============================================================"
