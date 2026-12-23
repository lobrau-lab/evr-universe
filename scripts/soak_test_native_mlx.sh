#!/usr/bin/env bash
# Opt-in native MLX Qwen2 soak test wrapper for evr-universe.
# Builds scripts/native_mlx_soak.go into /tmp (never modifies tracked files)
# and runs the soak harness in managed daemon mode with EVR_NATIVE_MLX=1 by default.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HARNESS_SRC="${REPO_ROOT}/scripts/native_mlx_soak.go"
TMP_BASE="${TMPDIR:-/tmp}"
TMP_BASE="${TMP_BASE%/}"
HARNESS_BIN="${TMP_BASE}/evr-native-mlx-soak"
EVRD_BIN="${EVR_EVRD_BIN:-${REPO_ROOT}/server/evrd}"
MODEL_ROOT="${EVR_MODEL_ROOT:-/Users/tk/projects/models}"
OUTPUT_PATH="${TMP_BASE}/evr-native-mlx-soak-$(date -u +%Y%m%d-%H%M%S).jsonl"

CONFIRMED="${EVR_SOAK_CONFIRM:-0}"
EXTERNAL_MODE=0
HAS_OUTPUT_FLAG=0
HAS_EVRD_FLAG=0
HAS_MODEL_ROOT_FLAG=0
PASS_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --yes|-y)
      CONFIRMED=1
      ;;
    --url|--url=*)
      EXTERNAL_MODE=1
      PASS_ARGS+=("$arg")
      ;;
    --output|--output=*)
      HAS_OUTPUT_FLAG=1
      PASS_ARGS+=("$arg")
      ;;
    --evrd|--evrd=*)
      HAS_EVRD_FLAG=1
      PASS_ARGS+=("$arg")
      ;;
    --model-root|--model-root=*)
      HAS_MODEL_ROOT_FLAG=1
      PASS_ARGS+=("$arg")
      ;;
    *)
      PASS_ARGS+=("$arg")
      ;;
  esac
done

if [[ ! -f "${HARNESS_SRC}" ]]; then
  echo "ERROR: soak harness source not found: ${HARNESS_SRC}" >&2
  exit 1
fi

if [[ "${EXTERNAL_MODE}" -eq 0 && "${CONFIRMED}" != "1" ]]; then
  echo "Managed soak mode will launch, stop, and restart a child evrd instance on an ephemeral loopback port."
  echo "Unrelated processes will not be touched; EVR_NATIVE_MLX=1 is scoped only to this child run."
  read -r -p "Proceed with live native MLX soak test? [y/N] " reply
  case "${reply}" in
    y|Y|yes|YES) ;;
    *)
      echo "Aborted. Pass --yes or EVR_SOAK_CONFIRM=1 to run non-interactively."
      exit 1
      ;;
  esac
fi

if [[ ! -x "${HARNESS_BIN}" || "${HARNESS_SRC}" -nt "${HARNESS_BIN}" ]]; then
  echo "==> Building soak harness to ${HARNESS_BIN}..."
  (cd "${REPO_ROOT}" && go build -o "${HARNESS_BIN}" "${HARNESS_SRC}")
fi

CMD_ARGS=()
if [[ "${EXTERNAL_MODE}" -eq 0 ]]; then
  if [[ "${HAS_EVRD_FLAG}" -eq 0 ]]; then
    if [[ ! -x "${EVRD_BIN}" ]]; then
      echo "ERROR: evrd binary not found or not executable: ${EVRD_BIN}" >&2
      exit 1
    fi
    CMD_ARGS+=(--evrd "${EVRD_BIN}")
  fi
  if [[ "${HAS_MODEL_ROOT_FLAG}" -eq 0 ]]; then
    CMD_ARGS+=(--model-root "${MODEL_ROOT}")
  fi
  CMD_ARGS+=(--native-mlx)
fi

if [[ "${HAS_OUTPUT_FLAG}" -eq 0 ]]; then
  CMD_ARGS+=(--output "${OUTPUT_PATH}")
fi

echo "==> Running native MLX soak harness..."
set +e
(
  cd "${REPO_ROOT}"
  EVR_NATIVE_MLX=1 "${HARNESS_BIN}" ${CMD_ARGS[@]+"${CMD_ARGS[@]}"} ${PASS_ARGS[@]+"${PASS_ARGS[@]}"}
)
RC=$?
set -e

if [[ "${HAS_OUTPUT_FLAG}" -eq 0 ]]; then
  echo "JSONL output: ${OUTPUT_PATH}"
fi
exit "${RC}"
