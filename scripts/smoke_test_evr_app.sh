#!/usr/bin/env bash
# Clean-environment smoke test for EVR.app development bundle.
# Launches EVR.app/Contents/MacOS/evrd with minimal system PATH (no Homebrew PATH)
# and verifies:
#   1. ggml backend plugins load from EVR.app/Contents/Frameworks/ (MTL, BLAS, CPU)
#   2. MLX runtime probe returns structured JSON without aborting evrd
#   3. Native EVR inference succeeds through bundled libevr.dylib
#   4. Native GGUF inference succeeds through bundled libggml-metal.so when
#      Metal is accessible (or when --require-gguf-infer is passed)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_DIR="${REPO_ROOT}/dist/EVR.app"
MODEL_ROOT="${EVR_MODEL_ROOT:-/Users/tk/projects/models}"
REQUIRE_GGUF_INFER=0

for arg in "$@"; do
  case "$arg" in
    --require-gguf-infer)
      REQUIRE_GGUF_INFER=1
      ;;
    *.app)
      APP_DIR="$arg"
      ;;
    *)
      MODEL_ROOT="$arg"
      ;;
  esac
done

EVRD_BIN="${APP_DIR}/Contents/MacOS/evrd"
FW_DIR="${APP_DIR}/Contents/Frameworks"

if [[ ! -x "${EVRD_BIN}" ]]; then
  echo "ERROR: bundled evrd binary not found or not executable: ${EVRD_BIN}" >&2
  exit 1
fi

echo "==> Running clean-environment EVR.app --self-check (no Homebrew PATH)..."
SELF_CHECK_JSON="$(
  env -i \
    PATH="/usr/bin:/bin" \
    HOME="${HOME}" \
    TMPDIR="${TMPDIR:-/tmp}" \
    "${EVRD_BIN}" \
    --self-check \
    --self-check-infer \
    --model-root "${MODEL_ROOT}" \
    --native-gguf
)"

echo "${SELF_CHECK_JSON}"

EXPECTED_FW_DIR="$(cd "${FW_DIR}" && pwd)"

/usr/bin/python3 - "${EXPECTED_FW_DIR}" "${SELF_CHECK_JSON}" "${REQUIRE_GGUF_INFER}" <<'PY'
import json, sys

expected_fw = sys.argv[1]
data = json.loads(sys.argv[2])
require_gguf = sys.argv[3] == "1"

ggml_dir = data.get("ggml_backend_dir", "")
backends = data.get("ggml_backends") or []
mlx_probe = data.get("mlx_probe") or {}

if ggml_dir != expected_fw:
    sys.exit(f"FAIL: ggml_backend_dir={ggml_dir!r}, expected bundled {expected_fw!r}")

for needed in ("MTL", "BLAS", "CPU"):
    if needed not in backends:
        sys.exit(f"FAIL: expected bundled ggml backend {needed!r} in {backends!r}")

if not mlx_probe.get("cgo_enabled"):
    sys.exit("FAIL: mlx_probe.cgo_enabled is false in bundled evrd")

if not mlx_probe.get("metal_available") and not mlx_probe.get("probe_error"):
    sys.exit("FAIL: mlx_probe reported metal_available=false without structured probe_error")

if data.get("evr_models") and not data.get("evr_infer_ok"):
    sys.exit(f"FAIL: native EVR inference through bundle failed: {data.get('evr_infer_error')}")

metal_accessible = bool(mlx_probe.get("metal_available"))
if data.get("gguf_infer_model"):
    if data.get("gguf_infer_ok"):
        print(f"PASS: native GGUF inference succeeded via bundle ({data.get('gguf_infer_model')}): {data.get('gguf_infer_preview')!r}")
    elif require_gguf or metal_accessible:
        sys.exit(f"FAIL: native GGUF inference through bundle failed: {data.get('gguf_infer_error')}")
    else:
        print(f"NOTE: native GGUF Metal inference skipped/blocked in headless sandbox ({data.get('gguf_infer_error')}); run with --require-gguf-infer in Terminal for live GPU check.")

print(f"PASS: ggml plugins loaded from {ggml_dir} ({', '.join(backends)})")
print(f"PASS: MLX probe returned structured JSON without abort (metal={mlx_probe.get('metal_available')}, err={mlx_probe.get('probe_error', '')!r})")
if data.get("evr_infer_ok"):
    print(f"PASS: native EVR inference succeeded via bundle ({data.get('evr_infer_model')}): {data.get('evr_infer_preview')!r}")
PY
