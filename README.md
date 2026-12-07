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

Run tests with:

```sh
go test ./...
```

`server/opencode_wire.sh` writes a project-local OpenCode provider config and
runs authenticated model/chat smoke checks. It refuses to overwrite an
existing `opencode.json`.
