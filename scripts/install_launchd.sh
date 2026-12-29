#!/usr/bin/env bash
set -euo pipefail

LABEL="com.evr.evrd"
PLIST_DIR="${HOME}/Library/LaunchAgents"
PLIST_PATH="${PLIST_DIR}/${LABEL}.plist"
LOG_DIR="${HOME}/.evr/logs"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EVRD_BIN="${EVRD_BIN:-${REPO_ROOT}/server/evrd}"
PROVIDERS_FILE="${EVR_PROVIDERS_FILE:-${REPO_ROOT}/providers.json}"
EVR_ADDR="${EVR_ADDR:-127.0.0.1:8080}"
UID_NUM="$(id -u)"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--install | --uninstall | --status]

Installs an always-on macOS LaunchAgent (${LABEL}) for evrd with:
  - RunAtLoad + KeepAlive (auto-restarts on crash, starts on login)
  - Logs under ${LOG_DIR}/evrd.{stdout,stderr}.log
  - Auto-wired providers.json (${PROVIDERS_FILE})

Environment overrides:
  EVRD_BIN            Path to evrd binary (default: ${EVRD_BIN})
  EVR_PROVIDERS_FILE  Path to providers.json (default: ${PROVIDERS_FILE})
  EVR_ADDR            Listen address (default: ${EVR_ADDR})
EOF
}

case "${1:---install}" in
  -h|--help)
    usage
    exit 0
    ;;
  --status)
    if launchctl print "gui/${UID_NUM}/${LABEL}" >/dev/null 2>&1; then
      echo "${LABEL}: loaded"
      launchctl print "gui/${UID_NUM}/${LABEL}" | grep -E "state =|pid =|last exit code =" || true
    else
      echo "${LABEL}: not loaded"
      exit 1
    fi
    exit 0
    ;;
  --uninstall)
    launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
    rm -f "${PLIST_PATH}"
    echo "Uninstalled ${LABEL} (${PLIST_PATH})."
    exit 0
    ;;
  --install)
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

if [[ ! -x "${EVRD_BIN}" ]]; then
  echo "error: evrd binary not found or not executable at ${EVRD_BIN}" >&2
  echo "hint: build it first with: cd ${REPO_ROOT} && CGO_ENABLED=1 go build -tags evr -o server/evrd ./server" >&2
  exit 1
fi

mkdir -p "${PLIST_DIR}" "${LOG_DIR}" "${HOME}/.evr"

cat > "${PLIST_PATH}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${EVRD_BIN}</string>
    <string>-addr</string>
    <string>${EVR_ADDR}</string>
  </array>
  <key>WorkingDirectory</key>
  <string>${REPO_ROOT}</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>EVR_PROVIDERS_FILE</key>
    <string>${PROVIDERS_FILE}</string>
    <key>EVR_LOG_ACTIVITY</key>
    <string>1</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>ThrottleInterval</key>
  <integer>3</integer>
  <key>StandardOutPath</key>
  <string>${LOG_DIR}/evrd.stdout.log</string>
  <key>StandardErrorPath</key>
  <string>${LOG_DIR}/evrd.stderr.log</string>
</dict>
</plist>
EOF

launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
launchctl bootstrap "gui/${UID_NUM}" "${PLIST_PATH}"
launchctl kickstart -k "gui/${UID_NUM}/${LABEL}"

echo "Installed and started ${LABEL}"
echo "  plist:  ${PLIST_PATH}"
echo "  binary: ${EVRD_BIN}"
echo "  addr:   ${EVR_ADDR}"
echo "  logs:   ${LOG_DIR}/evrd.stdout.log"
