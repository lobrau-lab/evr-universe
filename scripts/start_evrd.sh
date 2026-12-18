#!/usr/bin/env bash
set -euo pipefail

# start_evrd.sh — Start the EVR universal inference server (evrd) with
# StarNet's specialized multi-slot KV cache + persistent stateless response cache.

EVR_ROOT="/Users/tk/projects/evr-universe"
export EVR_WORKSPACE_ROOT="${EVR_WORKSPACE_ROOT:-$EVR_ROOT}"
export EVR_PROVIDERS_FILE="${EVR_PROVIDERS_FILE:-$EVR_ROOT/providers.json}"
export EVR_MODEL_PATH="${EVR_MODEL_PATH:-/Users/tk/projects/models/evr-v3/evr-v3-200m-code/evr-v3-200m-code.evrbin}"
export EVR_DEFAULT_MODEL="${EVR_DEFAULT_MODEL:-evr-qwen:3-coder}"

export EVR_CACHE_ENABLED="${EVR_CACHE_ENABLED:-1}"
export EVR_CACHE_PERSIST="${EVR_CACHE_PERSIST:-1}"
export EVR_MLX_KV_SLOTS="${EVR_MLX_KV_SLOTS:-4}"
export EVR_ALLOW_LOOPBACK_OLLAMA="${EVR_ALLOW_LOOPBACK_OLLAMA:-1}"

# If neither EVR_AUTH_TOKEN nor ~/.evr/auth_token is present, mint a session-local
# 48-char token so evrd can boot cleanly (loopback Ollama/StarNet routes stay keyless).
if [ -z "${EVR_AUTH_TOKEN:-}" ] && [ ! -f "$HOME/.evr/auth_token" ]; then
  export EVR_AUTH_TOKEN="$(/opt/homebrew/bin/python3 -c 'import secrets; print(secrets.token_urlsafe(36))')"
fi

cd "$EVR_ROOT"
exec "$EVR_ROOT/server/evrd" \
  -addr "${EVR_ADDR:-127.0.0.1:8080}" \
  "$@"
