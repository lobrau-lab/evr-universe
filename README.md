---
license: other
license_name: evr-attribution-commercial-1.0
license_link: LICENSE
language:
  - en
tags:
  - evr
  - recurrent
  - mlx
  - apple-silicon
---

# EVR Universe

EVR Universe is a private, local-first universal inference gateway and a
from-scratch recurrent model experiment.

## Quick Start

```sh
# Set up auth token
mkdir -p -m 700 "$HOME/.evr"
python3 -c 'import secrets; print(secrets.token_hex(32))' > "$HOME/.evr/auth_token"
chmod 600 "$HOME/.evr/auth_token"

# Build and run (requires existing .evrbin model)
export EVR_MODEL_PATH="$PWD/evr/model.evrbin"
go run -tags evr ./server

# Test the API
curl -H "Authorization: Bearer $(cat ~/.evr/auth_token)" \
  http://127.0.0.1:8080/v1/models

curl -H "Authorization: Bearer $(cat ~/.evr/auth_token)" \
  -H 'Content-Type: application/json' \
  -d '{"model":"evr-local","messages":[{"role":"user","content":"hello"}]}' \
  http://127.0.0.1:8080/v1/chat/completions
```

It contains:

- `evrd`: a Go service with authenticated, OpenAI-compatible chat and
  embeddings routes, dynamic provider/model routing, state snapshots, and an
  explicit local-action endpoint.
- EVR: the **Epistemic Vector-Recurrent Engine**, a blank-weight recurrent
  model prototype with a byte-level tokenizer, MLX trainer, `.evrbin`
  exporter, and native Apple Accelerate/Metal runtime.

This is a working universal gateway and research stack, not a claim that every
provider is installed or that a from-scratch model is frontier-grade. Until a
model is trained or a provider is configured, the server uses a deterministic
echo/hash backend. A model trained from blank weights on one laptop should be
expected to have narrow capability.
The current achievement is the complete local plumbing: authentication,
streaming, state persistence, scoped actions, tokenizer, model format, native
loader, and end-to-end verification.

## Capabilities

### Local API

The Go server listens on loopback by default and supports:

- `GET /v1/models`
- `GET /v1/stats` (cache hit/miss/entry counts and telemetry collection stats)
- `POST /v1/chat/completions` with JSON or SSE streaming
- `POST /v1/embeddings`
- `POST /v1/state/snapshot`
- `POST /v1/state/rollback`
- `POST /v1/actions`, a separate explicit-call surface

Every configured model is advertised by its configured ID. The built-in model
is `evr-local`; additional models are loaded from `EVR_PROVIDERS_FILE`. Every
route requires `Authorization: Bearer <EVR_AUTH_TOKEN>`.

### Universal provider gateway

The gateway normalizes two provider contracts:

1. `openai-compatible`: HTTP runtimes such as Ollama, llama.cpp server,
   MLX-LM servers, oMLX, MLX-Server, Nova-Claw, Engram/Threadline gateways,
   and future services that expose OpenAI-shaped chat and embeddings routes.
2. `command`: an explicit local executable that reads one JSON request from
   stdin and writes one JSON response to stdout. This is the escape hatch for
   future games, experiments, and model runtimes without an HTTP server.

Engram/Threadline is supported through the included `engram_provider.py`
bridge when `ENGRAM_BIN` and `ENGRAM_VAULT` are set. Engram's built-in Apple
Foundation Models path remains inside the Engram process; the bridge invokes
its local `engram ask` command and does not expose the vault through `evrd`.
StarNet is an orchestration harness rather than a standalone inference
endpoint, so it is not registered as a model until a dedicated authenticated
adapter for its `/api/run` contract is defined.

Copy [providers.example.json](providers.example.json), edit the endpoints and
commands, then start the server with:

```sh
export EVR_MODEL_PATH="$PWD/evr/model.evrbin"
export EVR_PROVIDERS_FILE="$PWD/providers.json"
export EVR_DEFAULT_MODEL="ollama-llama3"
go run -tags evr ./server
```

Requests select a provider by model ID in the normal OpenAI `model` field.
The command adapter accepts `{ "operation": "chat", "messages": [...] }` and
returns `{ "content": "..." }`, optionally with `"tool_calls"` and
`"truncated": true`. The shipped adapters implement `chat` only: an
`{ "operation": "embeddings" }` request returns an error, so use an
HTTP provider for embeddings. Provider API keys can be supplied with
`api_key_env`; credentials are never returned by `/v1/models`.

### Explicit local actions

The action API can list the selected workspace root, inspect or read a bounded
UTF-8 file, create a new file atomically, overwrite an existing file only
after a one-use 30-second confirmation, list processes with fixed `/bin/ps`
arguments, and send bounded OSC to `127.0.0.1:9000`.

Model output never invokes actions. File reads and process output are marked
as untrusted context. There is no arbitrary shell runner, deletion endpoint,
recursive filesystem access, `sudo`, `launchctl`, `osascript`, Accessibility
access, or Full Disk Access request.

### Model and verification tools

The `evr/` package can:

- generate reproducible synthetic training data
- ingest explicitly named local text/Markdown sources
- reject common credential and secret patterns before training
- train a byte-level BPE tokenizer from scratch
- train a recurrent model from random initialization with MLX
- export and validate strict `.evrbin` v1 files
- load and execute models through a native C ABI
- verify exact math/logic/schema/OSC tasks
- verify bounded Python/Go candidates when a usable macOS sandbox exists
- recheck successful traces before bounded, anchored resume updates

## Architecture

### Server

The Go service uses only the standard library. The router handles request
limits, bearer authentication, exact CORS allowlists, OpenAI-shaped responses,
SSE, snapshots, rollback, and the explicit action surface. A provider registry
routes each requested model to a built-in backend, native EVR, an
OpenAI-compatible HTTP service, or an explicit local command adapter.

Native EVR mode is enabled with the `evr` build tag and `EVR_MODEL_PATH`; Go calls
the native C ABI through cgo. Both are required to start: a build without the tag,
or a start without a model path, exits with an error rather than serving echo text.
Configured providers are independent of the EVR build tag.

Chat responses report `finish_reason` accurately: `stop` for a completed answer,
`length` when generation hit the output token limit, and `tool_calls` when the
provider returned calls (the `empty_output` quality gate is bypassed whenever
`tool_calls` are present). A prompt that does not fit the backend's context window is
trimmed to it (system turns first, then the newest turns) and the response carries
`X-EVR-Prompt-Truncated: true`; requests that include `tools` for a backend that
cannot emit tool calls are rejected with HTTP 400 `tools_unsupported` instead of
having the array silently dropped.

The default bind address is `127.0.0.1:8080`. Non-loopback addresses are
rejected by default unless `EVR_ALLOW_NON_LOOPBACK=1` is explicitly set.

### EVR

EVR divides hidden width into recurrent heads. Each layer/head owns a bounded
fast-weight matrix. Each token produces queries, keys, values, write gates, and
a positive time constant. The state decays and receives a bounded delta update.

```text
state size = layers × heads × head_size × head_size
```

State is fixed by model size rather than conversation length, so it does not
grow like a quadratic attention cache. It is not literally constant in model
size. State values are clamped, non-finite updates are rejected, and native
inference supports reset, save, and restore.

The native runtime is currently causal and greedy. The MLX trainer handles
next-token loss. The verified-trace loop performs bounded resume updates with
an L2 anchor. Verification means that an output passed a deterministic,
caller-selected check; it does not make generated content automatically safe.

See [evr/SPEC_EVR.md](evr/SPEC_EVR.md) for the architecture and `.evrbin`
format.

### Security and provenance

Read [SOVEREIGNTY.md](SOVEREIGNTY.md), [COPYRIGHT_AND_IP.md](COPYRIGHT_AND_IP.md),
and [TERMS_OF_USE.md](TERMS_OF_USE.md). The security model is local
authentication plus explicit authorization, not a claim that a model is
intrinsically safe. External text, tool results, and files are data, and model
output cannot silently authorize an OS action.

## Compatibility

| Component | Target | Notes |
|---|---|---|
| OS | macOS on Apple Silicon | Native code uses Apple frameworks. |
| CPU | ARM64 Apple Silicon | M5 is intended; earlier Apple Silicon may work. |
| Go | 1.22+ | No third-party Go modules. |
| Python | 3.12+ recommended | MLX must support the installed Python version. |
| MLX | Local Apple MLX | Needed for training and MLX tests only. |
| Native build | Xcode Command Line Tools / `clang++` | Builds `libevr.dylib`. |
| Metal | Optional | Accelerate fallback is used when Metal is unavailable. |
| OpenCode | OpenAI-compatible provider support | Use `server/opencode_wire.sh`. |
| Linux/Windows | Not supported | The native backend needs Apple frameworks and the server requires it at startup. |

The verifier uses macOS `sandbox-exec` when available. It is deprecated and
may be blocked in headless, virtualized, or restricted sessions. In that case
code verification fails closed and the relevant tests skip; an unavailable
sandbox is not a successful verification.

## Installation

Required for the full path:

- macOS Apple Silicon
- Go 1.22+
- Python 3.12+
- Xcode Command Line Tools
- `curl`
- Python packages `mlx` and `numpy`

The server does not require Homebrew, Ollama, Llama, Qwen, downloaded weights,
or a cloud API.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
go test ./...
```

MLX is needed for training and the MLX tests; the native random-fixture smoke test
only needs NumPy.

## Run the server

The server always loads a native EVR model: `EVR_MODEL_PATH` is required, and the
binary must be built with `-tags evr`. Without either one, startup fails with an
explicit message instead of serving placeholder text.

### Native mode

```sh
make -C evr test
export EVR_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export EVR_MODEL_PATH="$PWD/evr/model.evrbin"
go run -tags evr ./server
```

Test it:

```sh
curl --fail --silent \
  -H "Authorization: Bearer $EVR_AUTH_TOKEN" \
  http://127.0.0.1:8080/v1/models

curl --fail --silent \
  -H "Authorization: Bearer $EVR_AUTH_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model":"evr-local","messages":[{"role":"user","content":"hello"}]}' \
  http://127.0.0.1:8080/v1/chat/completions
```

The native test builds a temporary random-only fixture, checks determinism and
state restoration, and compares the int8 artifact against the float32 one from the
same weights (worst relative logit error must stay under 5%). It does not create a
capable language model. `test_kernel` prints whether Metal compute was available;
when the Metal shader compiler is missing, `shaders.metallib` is not built and the
kernel reports the Accelerate CPU fallback.

### OpenCode

With the server running:

```sh
export EVR_AUTH_TOKEN="the-same-token-used-by-evrd"
./server/opencode_wire.sh
```

The helper creates a project-local `opencode.json` only when one does not
already exist, configures `@ai-sdk/openai-compatible` with a `/v1` base URL,
and runs authenticated model/chat smoke checks. The config is Git-ignored.

## Train and export

A normal bootstrap sequence is:

```sh
python -m evr.corpus \
  --source README.md \
  --source evr/SPEC_EVR.md \
  --force

python -m evr.train \
  --corpus evr/corpus.generated.jsonl \
  --vocab-size 4096 \
  --hidden-size 256 \
  --n-layers 6 \
  --n-heads 8 \
  --max-steps 400 \
  --force

python -m evr.export_evrbin --force
```

Default local artifacts:

```text
evr/corpus.generated.jsonl
evr/tokenizer.json
evr/model.npz
evr/model.evrbin
```

`evr/build_corpora.py` automatically skips synthetic `send_osc` / `Emit OSC` / `idle_`
boilerplate when assembling `corpus.chat.en.jsonl` and `corpus.code.en.jsonl`.

They are Git-ignored because data and checkpoints may be large or sensitive.
The privacy filter is heuristic. Review every source and never train on
credentials, private keys, API tokens, raw personal records, or data without
permission.

To resume:

```sh
python -m evr.train \
  --resume \
  --corpus evr/corpus.generated.jsonl \
  --tokenizer evr/tokenizer.json \
  --weights evr/model.npz \
  --max-steps 100 \
  --max-loss-increase 0.05

python -m evr.export_evrbin --force
```

The trainer writes checkpoints atomically and rejects a resume that exceeds the
configured evaluation-loss increase.

## Verified trace loop

This loop is manual and bounded; it does not run continuously and it never
grants the model permission to execute actions.

```sh
python -m evr.rlvr_loop \
  --tasks evr/rlvr_tasks.example.jsonl \
  --weights evr/model.npz \
  --tokenizer evr/tokenizer.json \
  --output evr/model.evrbin
```

Tasks can cover exact answers, math, logic, constrained JSON, loopback OSC
schemas, and sandboxed Python/Go checks. Passing traces are rechecked before
distillation; failed or regressed updates keep the previous checkpoint.

## Settings

### Server settings

| Setting | Default | Meaning |
|---|---|---|
| `EVR_AUTH_TOKEN` | none | Required token; at least 32 safe ASCII characters. |
| `~/.evr/auth_token` | none | Owner-only fallback; directory `0700`, file `0600`. |
| `EVR_ADDR` | `127.0.0.1:8080` | Loopback listen address and port. |
| `-addr` | `EVR_ADDR` | Command-line listen override. |
| `EVR_MODEL_PATH` | none | Required local `.evrbin`; startup fails without it. |
| `EVR_PROVIDERS_FILE` | none | `providers.json` with additional providers. `install_agent.sh` sets it when the file exists. |
| `EVR_WORKSPACE_ROOT` | current directory | Git workspace exposed to actions. |
| `EVR_CORS_ORIGINS` | none | Comma-separated exact HTTP(S) origins. |
| `EVR_NEUROPLASTIC_STATE` | none | Adapter state dir; unset disables memory enrichment of prompts. |
|| `EVR_RESIDENCY_BUDGET_MB` | 24576 | Estimated RAM cap for persistent provider workers before LRU eviction. |
|| `EVR_RATE_LIMIT` | 100 | Max requests per minute globally; extra 50 req/min per-IP limit applied automatically. |
|| `EVR_PYTHON` | `sys.executable` | Interpreter for provider workers and model discovery. |
| `EVR_BASE_URL` | `http://127.0.0.1:8080/v1` | URL used by OpenCode helper. |
| `EVR_VERIFY_PORT` | random free port | Port used by stack verification. |
| `EVR_ALLOW_NON_LOOPBACK` | `0` | Explicit opt-in (`1`) to bind non-loopback LAN addresses. |
| `EVR_LOG_ACTIVITY` | `0` | Set to `1` for live `[LLM]` and `[evr]` terminal activity logs. |
| `EVR_REQUIRE_QUALITY` | `0` | Set to `1` to enforce `empty_output`/degraded-response quality gates. |
| `EVR_CACHE_ENABLED` | `1` (server) | Enable bounded in-memory LRU/TTL response cache for deterministic (`temperature <= 0.2`) requests (`0` disables; `X-EVR-Cache: bypass` skips per request). |
| `EVR_CACHE_MAX_ENTRIES` | `256` | Max cached chat completion responses in memory. |
| `EVR_CACHE_TTL` | `15m` | Expiration duration for cached chat responses. |
| `EVR_CACHE_ALL` | `0` | Set to `1` to cache requests regardless of `temperature`. |
| `EVR_TELEMETRY_ENABLED` | `1` (server) | Append secret-filtered, quality-checked interactions to JSONL for EVR training (`0` disables). |
| `EVR_TELEMETRY_FILE` | `~/.evr/telemetry/interactions.jsonl` | Output path for collected server telemetry & training pairs (auto-ingested by `evr.build_corpora`). |

Secure token-file setup:

```sh
mkdir -p -m 700 "$HOME/.evr"
python3 -c 'import secrets; print(secrets.token_hex(32))' > "$HOME/.evr/auth_token"
chmod 600 "$HOME/.evr/auth_token"
```

The service refuses weak tokens, symlinked token files, unsafe permissions, and
non-owner token files.

### Trainer settings

The trainer accepts `--corpus`, `--tokenizer`, `--weights`,
`--vocab-size`, `--hidden-size`, `--n-layers`, `--n-heads`,
`--block-size`, `--batch-size`, `--epochs`, `--max-steps`,
`--eval-batches`, `--learning-rate`, `--anchor-strength`,
`--max-grad-norm`, `--seed`, `--resume`, `--max-loss-increase`, and
`--force`.

The intended first profile is vocabulary 4,096, hidden width 256, six layers,
eight heads, batch size four, and 400 steps. Reduce dimensions or steps on a
smaller machine.

## Verification and troubleshooting

Run the full check from a clean Git tree:

```sh
scripts/verify_stack.sh
```

It builds the native fixture, runs native-tagged Go tests, starts an isolated
server, checks authentication, SSE, embeddings, snapshots/rollback, OpenCode
configuration, and scoped action confirmation.

- **Authentication error:** export a token or create secure
  `~/.evr/auth_token`.
- **No Metal device:** native smoke tests can use Accelerate; MLX training needs
  a usable Apple GPU session.
- **Metal compiler unavailable:** install/repair Xcode Command Line Tools.
- **Sandbox unavailable:** verification fails closed; use a supported host or a
  VM-backed isolated runner for untrusted code.
- **Port in use:** set `EVR_ADDR` or `EVR_VERIFY_PORT`, keeping it loopback.
- **Native model load fails:** rebuild/export the `.evrbin` with matching
  tokenizer and architecture dimensions.
- **OpenCode config exists:** inspect it and update it intentionally; the
  helper refuses to overwrite it.

## Recommendations

1. Add fixed loss, perplexity, throughput, memory, and state-restore benchmarks
   before scaling the model.
2. Replace the heuristic secret filter with an auditable source manifest and
   human review.
3. Move untrusted code verification into a maintained VM or dedicated sandbox;
   treat deprecated `sandbox-exec` only as a compatibility fallback.
4. Keep held-out data, fixed seeds, regression thresholds, and ablations for
   recurrence, gates, and adaptation.
5. Add signing/key management to a future `.evrbin` version; v1 validates
   structure and finite tensors but does not provide authenticity.
6. Keep new OS/game capabilities as explicit, separately tested endpoints.
7. Add CI on a real Apple Silicon runner; headless hosts cannot establish the
   full native/MLX path.

Do not add cloud inference, downloaded third-party weights, arbitrary command
execution, or autonomous background behavior without an explicit security and
provenance design.

## Layout

```text
server/       Go API, auth, policy, actions, placeholder/native backend
evr/          tokenizer, corpus, trainer, verifier, exporter, native runtime
scripts/      end-to-end verification and optional LaunchAgent installer
launchd/      LaunchAgent template filled by the installer
tests/        Python verifier, export, and trace-loop tests
```

The project is private and proprietary. Review the legal and provenance
documents before copying, training on, redistributing, or integrating code or
model artifacts.
