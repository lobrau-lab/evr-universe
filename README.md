# EVR Universe

Private local prototype, initialized from a new Git repository. The Go service
currently uses a deterministic echo/hash placeholder; it is not a trained
language model and its embeddings are not semantic.

## Run the local server

```sh
export EVR_AUTH_TOKEN="$(openssl rand -hex 32)"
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

No filesystem, process, game, OSC, or other action executor is present. The
server can return text only; prompt content does not grant host permissions.

## From-scratch model prototype

The `evr/` package contains a byte-level BPE tokenizer, synthetic corpus
generator, MLX recurrent training prototype, and `.evrbin` exporter. It starts
from random initialization and is expected to have very low language
capability. Corpus generation uses synthetic examples by default; local files
are included only when passed explicitly with `--source`, and inputs flagged
by the privacy filter are excluded. Review generated data before training.

```sh
python3 -m evr.corpus
python3 -m evr.train
python3 -m evr.export_evrbin --hidden-size 32 --state-size 1024
python3 -m unittest evr.test_tokenizer evr.test_corpus evr.test_export_evrbin evr.test_train
```

The trainer reports loss/perplexity on a subset of training batches and learns
structural verification tokens from examples; it does not execute candidate
code, prove correctness, or distill verified successes. No generated model or
training corpus is committed. The secret filter is heuristic, not a guarantee:
review selected sources manually and never pass credential stores or sensitive
personal records. The native loader/server integration is not implemented yet.

The native C ABI and `.evrbin` loader are in `evr/`. Run
`make -C evr test` to build the library and execute a deterministic random-only
fixture test. When the Metal compiler is available, the build also compiles the
compute shader; otherwise it uses the Accelerate CPU fallback. A Metal-enabled
build requires the full Apple Metal toolchain.

Run tests with:

```sh
go test ./...
```

`server/opencode_wire.sh` writes a project-local OpenCode provider config and
runs authenticated model/chat smoke checks. It refuses to overwrite an
existing `opencode.json`.
