#!/bin/sh
set -eu
umask 077

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
label=com.lordlobrau.evr
uid=$(id -u)

if [ "$(uname -s)" != Darwin ] || [ "$uid" -eq 0 ]; then
  echo "Run this installer as the logged-in macOS user, not as root." >&2
  exit 1
fi
: "${EVR_AUTH_TOKEN:?Set EVR_AUTH_TOKEN in the installer environment}"
if ! python3 -c 'import re,sys; raise SystemExit(0 if re.fullmatch(r"[A-Za-z0-9._~-]{32,}", sys.argv[1]) else 1)' "$EVR_AUTH_TOKEN"; then
  echo "EVR_AUTH_TOKEN must be at least 32 safe ASCII characters." >&2
  exit 1
fi
model=${EVR_MODEL_PATH:-"$root/evr/model.evrbin"}
if [ ! -f "$model" ]; then
  echo "Model file not found: $model (train/export a local model first)" >&2
  exit 1
fi

model=$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$model")
if ! python3 -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",8080)); s.close()' 2>/dev/null; then
  echo "127.0.0.1:8080 is already in use; stop its owner before installing." >&2
  exit 1
fi
printf 'Build, sign, and load %s for this user? [y/N] ' "$label"
read answer
case "$answer" in
  y|Y|yes|YES) ;;
  *) echo "No files changed."; exit 0 ;;
esac

application_dir="$HOME/Library/Application Support/EVR"
agent_dir="$HOME/Library/LaunchAgents"
log_dir="$HOME/Library/Logs/EVR"
binary="$application_dir/evrd"
plist="$agent_dir/$label.plist"
mkdir -p "$application_dir" "$agent_dir" "$log_dir"
chmod 700 "$application_dir" "$log_dir"

if launchctl print "gui/$uid/$label" >/dev/null 2>&1; then
  echo "$label is already loaded; unload it manually before replacing it." >&2
  exit 1
fi
if [ -e "$plist" ] || [ -e "$binary" ]; then
  echo "Refusing to overwrite an existing agent install." >&2
  exit 1
fi

make -C "$root/evr" libevr.dylib
temporary_binary="$application_dir/evrd.new"
trap 'rm -f "$temporary_binary"' EXIT HUP INT TERM
(
  cd "$root"
  go build -tags evr -o "$temporary_binary" ./server
)
EVR_TEST_MODEL="$model" go test -count=1 -tags evr ./server -run TestEVRBackendSnapshotRestoresDeterministicGeneration
codesign --force --deep --sign - --identifier "$label" "$temporary_binary"
codesign --verify --deep --strict "$temporary_binary"
chmod 700 "$temporary_binary"
mv "$temporary_binary" "$binary"

python3 - "$root/launchd/$label.plist" "$plist" "$binary" "$root" "$model" "$EVR_AUTH_TOKEN" "$log_dir" <<'PY'
import os
import plistlib
import re
import sys

template, destination, binary, workspace, model, token, log_dir = sys.argv[1:]
if not re.fullmatch(r"[A-Za-z0-9._~-]{32,}", token):
    raise SystemExit("EVR_AUTH_TOKEN must be at least 32 safe ASCII characters")
with open(template, "rb") as source:
    values = plistlib.load(source)
values["ProgramArguments"] = [binary]
values["WorkingDirectory"] = workspace
values["EnvironmentVariables"].update({
    "EVR_AUTH_TOKEN": token,
    "EVR_MODEL_PATH": model,
    "EVR_WORKSPACE_ROOT": workspace,
})
values["StandardOutPath"] = os.path.join(log_dir, "evrd.log")
values["StandardErrorPath"] = os.path.join(log_dir, "evrd.error.log")
with open(destination, "xb") as target:
    plistlib.dump(values, target, sort_keys=True)
os.chmod(destination, 0o600)
PY

launchctl bootstrap "gui/$uid" "$plist"
echo "Loaded $label at 127.0.0.1:8080. No Full Disk Access or Accessibility grant is requested."
