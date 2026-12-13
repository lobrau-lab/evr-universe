#!/bin/sh
set -eu
umask 077

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
label=com.lordlobrau.evr
uid=$(id -u)
install_yes=${EVR_INSTALL_YES:-0}
case "${1:-}" in
  --yes) install_yes=1 ;;
  "") ;;
  *) echo "Usage: $0 [--yes]" >&2; exit 2 ;;
esac

if [ "$(uname -s)" != Darwin ] || [ "$uid" -eq 0 ]; then
  echo "Run this installer as the logged-in macOS user, not as root." >&2
  exit 1
fi
if [ -z "${EVR_AUTH_TOKEN:-}" ]; then
  EVR_AUTH_TOKEN=$(python3 - "$HOME/.evr/auth_token" <<'PY'
import os
import re
import stat
import sys

path = sys.argv[1]
directory = os.path.dirname(path)
directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
try:
    directory_info = os.fstat(directory_fd)
    if (not stat.S_ISDIR(directory_info.st_mode) or stat.S_IMODE(directory_info.st_mode) != 0o700
            or directory_info.st_uid != os.getuid()):
        raise SystemExit("~/.evr must be an owner-only 0700 directory")
    descriptor = os.open("auth_token", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
    with os.fdopen(descriptor, "r", encoding="ascii") as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_uid != os.getuid()):
            raise SystemExit("~/.evr/auth_token must be an owner-only 0600 regular file")
        token = source.read(1025).strip()
finally:
    os.close(directory_fd)
if len(token) > 1024 or not re.fullmatch(r"[A-Za-z0-9._~-]{32,}", token):
    raise SystemExit("~/.evr/auth_token is invalid")
print(token)
PY
  )
  export EVR_AUTH_TOKEN
fi
if ! EVR_AUTH_TOKEN="$EVR_AUTH_TOKEN" python3 -c 'import os,re; raise SystemExit(0 if re.fullmatch(r"[A-Za-z0-9._~-]{32,}", os.environ.get("EVR_AUTH_TOKEN", "")) else 1)'; then
  echo "EVR_AUTH_TOKEN must be at least 32 safe ASCII characters." >&2
  exit 1
fi
model=${EVR_MODEL_PATH:-"$root/evr/model.evrbin"}
if [ ! -f "$model" ]; then
  echo "Model file not found: $model (train/export a local model first)" >&2
  exit 1
fi

model=$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$model")
providers_file="$root/providers.json"
if [ ! -f "$providers_file" ]; then
  echo "No providers.json at $providers_file; the gateway will serve evr-local only." >&2
  echo "Generate one with: python3 server/adapters/discover_providers.py --providers-file providers.json" >&2
  providers_file=""
fi
if ! python3 -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",8080)); s.close()' 2>/dev/null; then
  echo "127.0.0.1:8080 is already in use; stop its owner before installing." >&2
  exit 1
fi
if [ "$install_yes" != 1 ]; then
  printf 'Build, sign, and load %s for this user? [y/N] ' "$label"
  read answer
  case "$answer" in
    y|Y|yes|YES) ;;
    *) echo "No files changed."; exit 0 ;;
  esac
fi

if launchctl print "gui/$uid/$label" >/dev/null 2>&1; then
  launchctl bootout "gui/$uid/$label"
fi
launchctl disable "gui/$uid/$label"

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

plutil -lint "$root/launchd/$label.plist"
make -C "$root/evr" libevr.dylib
codesign --force --deep --sign - --identifier "$label" "$root/evr/libevr.dylib"
codesign --verify --deep --strict "$root/evr/libevr.dylib"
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

EVR_AUTH_TOKEN="$EVR_AUTH_TOKEN" python3 - "$root/launchd/$label.plist" "$plist" "$binary" "$root" "$model" "$log_dir" "$providers_file" <<'PY'
import os
import plistlib
import re
import sys

template, destination, binary, workspace, model, log_dir, providers_file = sys.argv[1:]
token = os.environ.get("EVR_AUTH_TOKEN", "")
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
if providers_file:
    values["EnvironmentVariables"]["EVR_PROVIDERS_FILE"] = providers_file
values["StandardOutPath"] = os.path.join(log_dir, "evrd.log")
values["StandardErrorPath"] = os.path.join(log_dir, "evrd.error.log")
with open(destination, "xb") as target:
    plistlib.dump(values, target, sort_keys=True)
os.chmod(destination, 0o600)
PY
plutil -lint "$plist"

launchctl enable "gui/$uid/$label"
launchctl bootstrap "gui/$uid" "$plist"
echo "Loaded $label at 127.0.0.1:8080. No Full Disk Access or Accessibility grant is requested."
