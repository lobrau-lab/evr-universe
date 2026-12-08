#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
config="$root/opencode.json"
base_url=${EVR_BASE_URL:-http://127.0.0.1:8080/v1}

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
: "${EVR_AUTH_TOKEN:?Set EVR_AUTH_TOKEN or create ~/.evr/auth_token}"

python3 - "$config" "$base_url" <<'PY'
import json
import os
import sys
from urllib.parse import urlsplit

destination, base_url = sys.argv[1:]
parsed = urlsplit(base_url)
if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path != "/v1" or parsed.query or parsed.fragment or parsed.username:
    raise SystemExit("EVR_BASE_URL must be an http://127.0.0.1:<port>/v1 URL")
config = {
    "$schema": "https://opencode.ai/config.json",
    "provider": {
        "evr-local": {
            "name": "EVR Local",
            "npm": "@ai-sdk/openai-compatible",
            "options": {"baseURL": base_url, "apiKey": "{env:EVR_AUTH_TOKEN}"},
            "models": {"evr-local": {"name": "EVR Local"}},
        }
    },
}
if os.path.exists(destination):
    with open(destination, encoding="utf-8") as file:
        existing = json.load(file)
    provider = existing.get("provider", {}).get("evr-local", {})
    options = provider.get("options", {})
    if (provider.get("npm") != "@ai-sdk/openai-compatible" or
            options.get("baseURL") != base_url or
            options.get("apiKey") != "{env:EVR_AUTH_TOKEN}" or
            "evr-local" not in provider.get("models", {})):
        raise SystemExit(f"Refusing to overwrite incompatible existing config: {destination}")
else:
    with open(destination, "x", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
        file.write("\n")
PY

curl --config - --fail --silent --show-error "$base_url/models" <<EOF
header = "Authorization: Bearer $EVR_AUTH_TOKEN"
EOF
printf '\n'
curl --config - --fail --silent --show-error "$base_url/chat/completions" <<EOF
header = "Authorization: Bearer $EVR_AUTH_TOKEN"
header = "Content-Type: application/json"
data = "{\"model\":\"evr-local\",\"messages\":[{\"role\":\"user\",\"content\":\"EVR smoke test\"}]}"
EOF
printf '\n'
