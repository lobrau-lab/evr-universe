# EVR Universe

Private local prototype, initialized from a new Git repository. By default,
the Go service uses a deterministic echo/hash placeholder; the optional native
backend loads a locally trained model and is expected to have very low
language capability.

## Run the local server

```sh
export EVR_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
go run ./server
```

By default the service listens only on `127.0.0.1:8080`. `EVR_ADDR` or
`-addr` can select another explicit loopback address and port; non-loopback
addresses are rejected. Optional browser origins can be listed exactly in
`EVR_CORS_ORIGINS`, separated by commas. With no list, browser cross-origin
requests are denied.

All API routes require `Authorization: Bearer $EVR_AUTH_TOKEN`. Supported
routes are `/v1/models`, `/v1/chat/completions`, `/v1/embeddings`,
`/v1/state/snapshot`, and `/v1/state/rollback`. Snapshots are in-memory and
disappear when the process exits.

`POST /v1/actions` is a separate, bearer-authenticated, explicit-call surface;
chat/model output never invokes it. `EVR_WORKSPACE_ROOT` selects the Git
workspace exposed to it (defaults to the current directory). Supported actions
are root-level `ls`, `stat`, bounded UTF-8 `read_file`, new-file `write_file`,
`ps` with fixed arguments, and OSC datagrams to `127.0.0.1:9000`. File reads are
returned inside `<untrusted_context>` markers. Overwriting an existing regular
file returns a 30-second, one-use `<|confirm|>` nonce; writes are atomic and
mode `0600`.

The action API deliberately has no arbitrary command runner, file deletion,
chmod, sudo, launchctl, osascript, ioreg, or access outside the selected Git
workspace. The optional installer uses `launchctl` only to load its own
per-user LaunchAgent; the service requests no Full Disk Access or Accessibility.

## From-scratch model prototype

The `evr/` package contains a byte-level BPE tokenizer, synthetic corpus
generator, MLX recurrent training prototype, and `.evrbin` exporter. It starts
from random initialization and is expected to have very low language
capability. Corpus generation uses synthetic examples by default; local files
are included only when passed explicitly with `--source`, and inputs flagged
by the privacy filter are excluded. Review generated data before training.
The native `/v1/embeddings` adapter currently returns a normalized slice of
model logits, not a semantically trained embedding.

```sh
python3 -m evr.corpus --source README.md --source evr/SPEC_EVR.md --force
python3 -m evr.train --vocab-size 4096 --hidden-size 256 --n-layers 6 --n-heads 8 --max-steps 400 --force
python3 -m evr.export_evrbin --force
python3 -m evr.rlvr_loop --tasks evr/rlvr_tasks.example.jsonl
python3 -m unittest discover -s .
```

The standalone trainer reports loss/perplexity on a subset of training batches.
The current target profile is 256 hidden, 6 recurrent layers, 8 heads, a
4096-token BPE vocabulary, and a bounded 400-step run. Model, tokenizer, corpus,
and trace artifacts remain local and gitignored.
`evr/verifier.py` adds exact math/logic, constrained JSON/OSC checks, and
Python/Go syntax+test execution under macOS `sandbox-exec`, with networking
denied, writes restricted to a temporary tree, user-home/volume/keychain reads
denied, timeouts, and CPU/file/open-file/process limits. If sandboxing is
unavailable, code checks fail closed. `evr/rlvr_loop.py` is manual-only:
reward-1 passing traces are rechecked before a bounded, anchored resume update;
loss regressions keep the prior checkpoint. Runtime trace data is gitignored.

The secret filter is heuristic, not a guarantee. Review input sources and
never pass credentials or sensitive personal records. macOS `sandbox-exec` is
deprecated and this runner cannot impose a reliable address-space limit on the
current Python runtime; use a VM-backed runner for untrusted/high-risk code.
The native backend is integrated behind the `evr` build tag.

The native C ABI and `.evrbin` loader are in `evr/`. Run
`make -C evr test` to build the library and execute a deterministic random-only
fixture test. The Metal library contains RMSNorm, recurrent-state, and output
vector-matrix kernels; the test reports whether they initialized. If Metal
compilation or device setup is unavailable, inference falls back to Accelerate.
A Metal-enabled build requires the full Apple Metal toolchain.

To opt into the native backend after building the library and exporting a
model, set `EVR_MODEL_PATH=evr/model.evrbin` and run
`go run -tags evr ./server`. Without the `evr` build tag, the server remains
dependency-light and uses its deterministic placeholder backend.

An optional per-user LaunchAgent template is in
`launchd/com.lordlobrau.evr.plist`. The server and OpenCode helper accept
`EVR_AUTH_TOKEN` from the environment or an owner-only `~/.evr/auth_token`.
`scripts/install_agent.sh` builds and ad-hoc signs `evrd`, injects the token
into a mode-0600 LaunchAgent plist, then asks before bootstrapping the agent.
It does not use `sudo`, request
Full Disk Access, or grant Accessibility. Ad-hoc signing does not guarantee
that TCC permissions survive rebuilds; review and grant any needed macOS
permissions manually, and only if you accept the access scope.

Run tests with:

```sh
go test ./...
```

`server/opencode_wire.sh` writes a project-local OpenCode provider config and
runs authenticated model/chat smoke checks. It refuses to overwrite an
existing `opencode.json`.

After committing all milestones, `scripts/verify_stack.sh` requires a
clean Git tree, builds/tests the native library, and exercises auth, OpenCode
configuration, chat/SSE, embeddings, state rollback, and scoped action
confirmation. If no model is available it uses a tiny deterministic random-only
fixture; set `EVR_MODEL_PATH` to test a trained `.evrbin` instead.
