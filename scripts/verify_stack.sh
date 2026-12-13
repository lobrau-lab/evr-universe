#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

if [ -n "$(git status --porcelain)" ]; then
  echo "working tree must be clean before stack verification" >&2
  exit 1
fi
if [ "$(git rev-list --count HEAD)" -lt 11 ]; then
  echo "expected the eleven staged project commits" >&2
  exit 1
fi

PYTHON=${EVR_PYTHON:-$(command -v python3)}
if ! "$PYTHON" -c 'import numpy' >/dev/null 2>&1 && [ -x /opt/homebrew/bin/python3 ]; then
  PYTHON=/opt/homebrew/bin/python3
fi

port=${EVR_VERIFY_PORT:-$("$PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')}
case "$port" in
  ''|*[!0-9]*) echo "EVR_VERIFY_PORT must be numeric" >&2; exit 1 ;;
esac
if [ "$port" -lt 1 ] || [ "$port" -gt 65535 ]; then
  echo "EVR_VERIFY_PORT must be between 1 and 65535" >&2
  exit 1
fi

tmp=$(mktemp -d "${TMPDIR:-/private/var/tmp}/evr-verify.XXXXXX")
server_pid=
cleanup() {
  if [ -n "$server_pid" ]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT HUP INT TERM

token=${EVR_AUTH_TOKEN:-$("$PYTHON" -c 'import secrets; print(secrets.token_hex(32))')}
model=${EVR_MODEL_PATH:-"$root/evr/model.evrbin"}
curl_config="$tmp/curl-auth.conf"
cat >"$curl_config" <<EOF
header = "Authorization: Bearer $token"
EOF
chmod 600 "$curl_config"
if [ ! -f "$model" ]; then
  model="$tmp/test-model.evrbin"
  "$PYTHON" -m evr.make_test_model --output "$model"
fi
model=$("$PYTHON" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$model")
action_workspace="$tmp/action-workspace"
mkdir -p "$action_workspace/.git"

make -C evr PYTHON="$PYTHON" test
echo "==> python unit tests (evr/)"
"$PYTHON" -m unittest discover -s evr -p 'test_*.py'
echo "==> python unit tests (tests/)"
"$PYTHON" -m unittest discover -s tests -t .
EVR_TEST_MODEL="$model" go test -count=1 -tags evr ./...
go build -tags evr -o "$tmp/evrd" ./server

addr="127.0.0.1:$port"
base_url="http://$addr/v1"
EVR_AUTH_TOKEN="$token" EVR_ADDR="$addr" EVR_MODEL_PATH="$model" EVR_WORKSPACE_ROOT="$action_workspace" \
  "$tmp/evrd" >"$tmp/server.log" 2>&1 &
server_pid=$!

ready=0
attempt=0
while [ "$attempt" -lt 50 ]; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    cat "$tmp/server.log" >&2
    echo "server process exited before becoming ready" >&2
    exit 1
  fi
  if curl --config "$curl_config" --fail --silent -o "$tmp/models.json" "$base_url/models"; then
    ready=1
    break
  fi
  attempt=$((attempt + 1))
  sleep 0.1
done
if [ "$ready" -ne 1 ]; then
  cat "$tmp/server.log" >&2
  echo "server did not become ready" >&2
  exit 1
fi

"$PYTHON" -c 'import json,sys; data=json.load(open(sys.argv[1])); assert any(m["id"]=="evr-local" for m in data["data"])' "$tmp/models.json"

bad_curl_config="$tmp/curl-bad-auth.conf"
cat >"$bad_curl_config" <<EOF
header = "Authorization: Bearer ${token}x"
EOF
chmod 600 "$bad_curl_config"
status=$(curl --config "$bad_curl_config" --silent --output "$tmp/unauthorized.json" --write-out '%{http_code}' "$base_url/models")
if [ "$status" != 401 ]; then
  echo "bad token returned HTTP $status, expected 401" >&2
  exit 1
fi
status=$(curl --config "$bad_curl_config" --silent --output "$tmp/action-unauthorized.json" --write-out '%{http_code}' \
  -H 'Content-Type: application/json' \
  -d '{"action":"ls"}' "$base_url/actions")
if [ "$status" != 401 ]; then
  echo "unauthorized action returned HTTP $status, expected 401" >&2
  exit 1
fi

curl --config "$curl_config" --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{"action":"ls"}' "$base_url/actions" >"$tmp/action-list.json"
"$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["data"] == []' "$tmp/action-list.json"
curl --config "$curl_config" --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{"action":"write_file","path":"note.txt","content":"before"}' \
  "$base_url/actions" >"$tmp/action-create.json"
curl --config "$curl_config" --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{"action":"write_file","path":"note.txt","content":"after"}' \
  "$base_url/actions" >"$tmp/action-challenge.json"
nonce=$("$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"]=="confirmation_required" and d["marker"]=="<|confirm|>"; print(d["nonce"])' "$tmp/action-challenge.json")
curl --config "$curl_config" --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d "{\"action\":\"confirm\",\"nonce\":\"$nonce\"}" "$base_url/actions" >"$tmp/action-confirm.json"
"$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="ok"' "$tmp/action-confirm.json"
if [ "$(cat "$action_workspace/note.txt")" != "after" ]; then
  echo "confirmed workspace write did not persist" >&2
  exit 1
fi
status=$(curl --config "$curl_config" --silent --output "$tmp/action-outside.json" --write-out '%{http_code}' \
  -H 'Content-Type: application/json' \
  -d '{"action":"read_file","path":"../README.md"}' "$base_url/actions")
if [ "$status" != 403 ]; then
  echo "outside-workspace action returned HTTP $status, expected 403" >&2
  exit 1
fi

if [ ! -e "$root/opencode.json" ]; then
  EVR_AUTH_TOKEN="$token" EVR_BASE_URL="$base_url" \
    "$root/server/opencode_wire.sh" >"$tmp/opencode-smoke.json"
fi
"$PYTHON" - "$root/opencode.json" "$base_url" <<'PY'
import json
import sys
from urllib.parse import urlsplit

with open(sys.argv[1], encoding="utf-8") as file:
    config = json.load(file)
provider = config["provider"]["evr-local"]
assert provider["npm"] == "@ai-sdk/openai-compatible"
parsed = urlsplit(provider["options"]["baseURL"])
assert parsed.scheme == "http" and parsed.hostname == "127.0.0.1" and parsed.path == "/v1"
assert provider["options"]["apiKey"] == "{env:EVR_AUTH_TOKEN}"
assert "evr-local" in provider["models"]
PY

curl --config "$curl_config" --fail --silent --show-error --no-buffer \
  -H 'Content-Type: application/json' \
  -d '{"model":"evr-local","stream":true,"messages":[{"role":"user","content":"stream smoke test"}]}' \
  "$base_url/chat/completions" >"$tmp/stream.txt"
grep -q '"object":"chat.completion.chunk"' "$tmp/stream.txt"
grep -q '^data: \[DONE\]$' "$tmp/stream.txt"

curl --config "$curl_config" --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{"model":"evr-local","input":"embedding smoke test"}' \
  "$base_url/embeddings" >"$tmp/embedding.json"
"$PYTHON" -c 'import json,sys; assert len(json.load(open(sys.argv[1]))["data"]) == 1' "$tmp/embedding.json"

curl --config "$curl_config" --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{}' "$base_url/state/snapshot" >"$tmp/snapshot.json"
snapshot_id=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$tmp/snapshot.json")
curl --config "$curl_config" --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{"model":"evr-local","messages":[{"role":"user","content":"advance state"}]}' \
  "$base_url/chat/completions" >/dev/null
curl --config "$curl_config" --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d "{\"snapshot_id\":\"$snapshot_id\"}" \
  "$base_url/state/rollback" >"$tmp/rollback.json"
"$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] == "rolled_back"' "$tmp/rollback.json"

if [ -n "$(git status --porcelain)" ]; then
  echo "verification left unexpected working-tree changes" >&2
  git status --short >&2
  exit 1
fi
git log --oneline -11
echo "EVR stack verification passed"
