#!/usr/bin/env bash
# Development macOS .app packager for EVR Universe (`evrd`).
#
# Creates:
#   EVR.app/
#     Contents/MacOS/evrd
#     Contents/Frameworks/   (libevr, libllama, libggml, libggml-base, libomp,
#                             and dynamically loaded ggml backend .so plugins)
#     Contents/Resources/    (shaders.metallib, providers.example.json)
#     Contents/Info.plist
#
# NOTE: This script produces a LOCAL DEVELOPMENT bundle (ad-hoc signed for
# Apple Silicon Mach-O validity after install_name_tool). It is NOT Developer ID
# signed or Apple-notarized and is not yet production-distributable.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${1:-${REPO_ROOT}/dist}"
APP_DIR="${OUT_DIR}/EVR.app"

EVRD_SRC="${REPO_ROOT}/server/evrd"
LIBEVR_SRC="${REPO_ROOT}/evr/libevr.dylib"
METALLIB_SRC="${REPO_ROOT}/evr/shaders.metallib"
PROVIDERS_EXAMPLE="${REPO_ROOT}/providers.example.json"
GGML_PLUGIN_SRC_DIR="${EVR_GGML_PLUGIN_SRC_DIR:-/opt/homebrew/opt/ggml/libexec}"

REQUIRED_GGML_PLUGINS=(
  "libggml-metal.so"
  "libggml-blas.so"
  "libggml-cpu-apple_m1.so"
  "libggml-cpu-apple_m2_m3.so"
  "libggml-cpu-apple_m4.so"
)

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: required ${label} missing at: ${path}" >&2
    exit 1
  fi
}

echo "==> Checking required artifacts and ggml backend plugins..."
require_file "${EVRD_SRC}" "evrd binary (build with: CGO_ENABLED=1 go build -tags evr -o server/evrd ./server)"
require_file "${LIBEVR_SRC}" "libevr.dylib"

for plugin in "${REQUIRED_GGML_PLUGINS[@]}"; do
  require_file "${GGML_PLUGIN_SRC_DIR}/${plugin}" "ggml backend plugin (${plugin})"
done

MACOS_DIR="${APP_DIR}/Contents/MacOS"
FW_DIR="${APP_DIR}/Contents/Frameworks"
RES_DIR="${APP_DIR}/Contents/Resources"

rm -rf "${APP_DIR}"
mkdir -p "${MACOS_DIR}" "${FW_DIR}" "${RES_DIR}"

cp -f "${EVRD_SRC}" "${MACOS_DIR}/evrd"
chmod 755 "${MACOS_DIR}/evrd"

# Copy Resources (Metal shader library + example provider config).
if [[ -f "${METALLIB_SRC}" ]]; then
  cp -f "${METALLIB_SRC}" "${RES_DIR}/shaders.metallib"
fi
if [[ -f "${PROVIDERS_EXAMPLE}" ]]; then
  cp -f "${PROVIDERS_EXAMPLE}" "${RES_DIR}/providers.example.json"
fi
QWEN2_GOLDEN="${REPO_ROOT}/server/testdata/qwen2_tokenizer_golden_v1.json"
if [[ -f "${QWEN2_GOLDEN}" ]]; then
  cp -f "${QWEN2_GOLDEN}" "${RES_DIR}/qwen2_tokenizer_golden_v1.json"
fi

# Recursively collect all non-system dylib and plugin dependencies (without modifying Homebrew).
declare -a QUEUE=()
is_bundled() {
  local base="$1"
  [[ -f "${FW_DIR}/${base}" ]]
}

copy_framework_artifact() {
  local src="$1"
  local base="$2"
  if [[ ! -f "$src" ]]; then
    echo "ERROR: required native library not found: ${src}" >&2
    exit 1
  fi
  if ! is_bundled "$base"; then
    # Follow symlink to real file so the bundle is completely self-contained.
    cp -L -f "$src" "${FW_DIR}/${base}"
    chmod 755 "${FW_DIR}/${base}"
    QUEUE+=("${FW_DIR}/${base}")
  fi
}

# Seed with libevr.dylib, libmlxc.dylib (+ mlx.metallib), and all required dynamically loaded ggml backend plugins.
copy_framework_artifact "${LIBEVR_SRC}" "libevr.dylib"
if [[ -f "/opt/homebrew/lib/libmlxc.dylib" ]]; then
  copy_framework_artifact "/opt/homebrew/lib/libmlxc.dylib" "libmlxc.dylib"
fi
if [[ -f "/opt/homebrew/opt/mlx/lib/mlx.metallib" ]]; then
  cp -L -f "/opt/homebrew/opt/mlx/lib/mlx.metallib" "${FW_DIR}/mlx.metallib"
fi
for plugin in "${REQUIRED_GGML_PLUGINS[@]}"; do
  copy_framework_artifact "${GGML_PLUGIN_SRC_DIR}/${plugin}" "${plugin}"
done

collect_deps() {
  local target="$1"
  local dep
  while IFS= read -r dep; do
    [[ -z "$dep" ]] && continue
    case "$dep" in
      /System/*|/usr/lib/*)
        continue
        ;;
      @rpath/*)
        local base="${dep#@rpath/}"
        if [[ "$base" == "libevr.dylib" ]]; then
          copy_framework_artifact "${LIBEVR_SRC}" "$base"
        elif [[ -f "/opt/homebrew/lib/${base}" ]]; then
          copy_framework_artifact "/opt/homebrew/lib/${base}" "$base"
        elif [[ -f "/opt/homebrew/opt/ggml/lib/${base}" ]]; then
          copy_framework_artifact "/opt/homebrew/opt/ggml/lib/${base}" "$base"
        elif [[ -f "/opt/homebrew/opt/llama.cpp/lib/${base}" ]]; then
          copy_framework_artifact "/opt/homebrew/opt/llama.cpp/lib/${base}" "$base"
        else
          echo "ERROR: cannot resolve @rpath dependency ${dep} from ${target}" >&2
          exit 1
        fi
        ;;
      /*)
        local base
        base="$(basename "$dep")"
        copy_framework_artifact "$dep" "$base"
        ;;
    esac
  done < <(otool -L "$target" | tail -n +2 | awk '{print $1}')
}

collect_deps "${MACOS_DIR}/evrd"

idx=0
while (( idx < ${#QUEUE[@]} )); do
  collect_deps "${QUEUE[$idx]}"
  idx=$((idx + 1))
done

# Verify required core libraries and ggml backend plugins are present in Contents/Frameworks/.
for req in libevr.dylib libllama.1.dylib libggml.1.dylib libggml-base.1.dylib libmlxc.dylib libmlx.dylib "${REQUIRED_GGML_PLUGINS[@]}"; do
  if [[ ! -f "${FW_DIR}/${req}" ]]; then
    echo "ERROR: expected bundled artifact ${req} missing from ${FW_DIR}" >&2
    exit 1
  fi
done

echo "==> Inspecting ggml backend plugins before rewriting (file / otool -L / LC_RPATH):"
for plugin in "${REQUIRED_GGML_PLUGINS[@]}"; do
  p="${FW_DIR}/${plugin}"
  file "$p"
  otool -L "$p"
  otool -l "$p" | awk '/cmd LC_RPATH/{f=1} f && /path /{print "  rpath:", $2; f=0}'
done

# Rewrite install names & rpaths on evrd, every bundled .dylib, and every bundled .so plugin.
# kind: "binary" | "dylib" | "plugin"
rewrite_macho() {
  local target="$1"
  local kind="$2"

  if [[ "$kind" == "dylib" ]]; then
    local base
    base="$(basename "$target")"
    install_name_tool -id "@rpath/${base}" "$target"
  fi

  local dep
  while IFS= read -r dep; do
    [[ -z "$dep" ]] && continue
    case "$dep" in
      /System/*|/usr/lib/*)
        continue
        ;;
      @rpath/*)
        continue
        ;;
      /*)
        local base
        base="$(basename "$dep")"
        if [[ "$kind" == "binary" ]]; then
          install_name_tool -change "$dep" "@executable_path/../Frameworks/${base}" "$target"
        else
          install_name_tool -change "$dep" "@rpath/${base}" "$target"
        fi
        ;;
    esac
  done < <(otool -L "$target" | tail -n +2 | awk '{print $1}')

  # Remove any absolute rpaths (e.g. /opt/homebrew/lib or build-tree paths).
  local rp
  while IFS= read -r rp; do
    [[ -z "$rp" ]] && continue
    case "$rp" in
      @executable_path/*|@loader_path/*|@loader_path)
        continue
        ;;
      /*)
        install_name_tool -delete_rpath "$rp" "$target" 2>/dev/null || true
        ;;
    esac
  done < <(otool -l "$target" | awk '/cmd LC_RPATH/{f=1} f && /path /{print $2; f=0}')

  if [[ "$kind" == "binary" ]]; then
    install_name_tool -add_rpath "@executable_path/../Frameworks" "$target" 2>/dev/null || true
  else
    install_name_tool -add_rpath "@loader_path" "$target" 2>/dev/null || true
  fi
}

echo "==> Rewriting install names and rpaths..."
for dylib in "${FW_DIR}"/*.dylib; do
  rewrite_macho "$dylib" "dylib"
done
for plugin in "${FW_DIR}"/*.so; do
  rewrite_macho "$plugin" "plugin"
done
rewrite_macho "${MACOS_DIR}/evrd" "binary"

# Re-sign ad-hoc so Apple Silicon arm64 Mach-O signatures stay valid locally.
echo "==> Applying local ad-hoc signatures (development only, NOT notarized)..."
for dylib in "${FW_DIR}"/*.dylib; do
  codesign --force --sign - "$dylib" >/dev/null 2>&1
done
for plugin in "${FW_DIR}"/*.so; do
  codesign --force --sign - "$plugin" >/dev/null 2>&1
done
codesign --force --sign - "${MACOS_DIR}/evrd" >/dev/null 2>&1

# Write Contents/Info.plist.
cat > "${APP_DIR}/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>evrd</string>
  <key>CFBundleIdentifier</key>
  <string>com.evruniverse.evrd</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>EVR</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.2.0-dev</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>LSUIElement</key>
  <true/>
</dict>
</plist>
PLIST

echo "==> Architecture verification (file):"
file "${MACOS_DIR}/evrd" "${FW_DIR}"/*.dylib "${FW_DIR}"/*.so

echo "==> Final linkage check (otool -L):"
otool -L "${MACOS_DIR}/evrd" "${FW_DIR}/libggml.1.dylib" "${FW_DIR}/libggml-base.1.dylib" "${FW_DIR}"/*.so

# Fail if any bundled binary, dylib, or .so plugin still references /opt/homebrew or build paths.
echo "==> Verifying zero /opt/homebrew runtime references across evrd, dylibs, and ggml .so plugins..."
for bin in "${MACOS_DIR}/evrd" "${FW_DIR}"/*.dylib "${FW_DIR}"/*.so; do
  if otool -L "$bin" | grep -q "/opt/homebrew"; then
    echo "ERROR: ${bin} still references /opt/homebrew!" >&2
    otool -L "$bin" >&2
    exit 1
  fi
  if otool -l "$bin" | awk '/cmd LC_RPATH/{f=1} f && /path /{print $2; f=0}' | grep -q "/opt/homebrew"; then
    echo "ERROR: ${bin} still has an /opt/homebrew LC_RPATH!" >&2
    exit 1
  fi
done

echo "==> Final EVR.app layout:"
find "${APP_DIR}" -maxdepth 4 | sort

echo ""
echo "Development bundle created at: ${APP_DIR}"
echo "NOTE: Ad-hoc signed for local development only — NOT Developer ID signed or notarized."
