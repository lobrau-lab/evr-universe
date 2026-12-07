#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
config="$root/opencode.json"
base_url=http://127.0.0.1:8080/v1

: "${EVR_AUTH_TOKEN:?Set EVR_AUTH_TOKEN to the same token used by evrd}"

if [ -e "$config" ]; then
  echo "Refusing to overwrite existing $config" >&2
  exit 1
fi

cat >"$config" <<'JSON'
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "evr-local": {
      "name": "EVR Local",
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "{env:EVR_AUTH_TOKEN}"
      },
      "models": {
        "evr-local": {
          "name": "EVR Local (deterministic placeholder)"
        }
      }
    }
  }
}
JSON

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
