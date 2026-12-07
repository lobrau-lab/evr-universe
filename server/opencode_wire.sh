#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
config="$root/opencode.json"
base_url=${EVR_BASE_URL:-http://127.0.0.1:8080/v1}

: "${EVR_AUTH_TOKEN:?Set EVR_AUTH_TOKEN to the same token used by evrd}"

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

curl --fail --silent --show-error \
  -H "Authorization: Bearer $EVR_AUTH_TOKEN" \
  "$base_url/models"
printf '\n'
curl --fail --silent --show-error \
  -H "Authorization: Bearer $EVR_AUTH_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model":"evr-local","messages":[{"role":"user","content":"EVR smoke test"}]}' \
  "$base_url/chat/completions"
printf '\n'
