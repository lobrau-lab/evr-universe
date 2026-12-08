# Implementation Plan: Universal LLM Gateway

## Overview

Evolve EVR Universe from a single EVR backend into a local-first, provider-agnostic OpenAI-compatible gateway. Models are registered by stable IDs and routed to HTTP or local command adapters, allowing Ollama, llama.cpp, MLX-family servers, Nova-Claw, Engram/Threadline, and future projects to plug in without API changes.

## Architecture Decisions

- Preserve `BackendEngine` as the normalized inference contract and add a registry above it.
- Use standard-library JSON configuration via `EVR_PROVIDERS_FILE`; no provider SDKs or vendor-specific dependencies.
- Use an OpenAI-compatible HTTP adapter for network/local servers and a JSON-over-stdin command adapter for arbitrary local runtimes.
- Select the backend from the request's `model` field; preserve `NewRouter` and `evr-local` compatibility.
- Keep upstream credentials in configuration and never expose them through `/v1/models`.

## Task List

### Phase 1: Provider foundation

- [x] Task 1: Add registry, provider configuration, OpenAI-compatible HTTP adapter, and command adapter.
- [x] Task 2: Route chat, embeddings, model listing, and snapshots through the registry while preserving legacy constructors.

### Checkpoint: Foundation

- [x] Existing server tests pass.
- [x] Mock HTTP provider and command provider tests pass.

### Phase 2: Runtime integration

- [x] Task 3: Load provider configuration from environment and document Ollama/llama.cpp/MLX/future-runtime examples.
- [x] Task 4: Add model/provider validation, upstream timeout/error handling, and response normalization tests.

### Checkpoint: Runtime

- [x] Configured models appear in `/v1/models`.
- [x] A chat request reaches the selected provider and returns normalized output.

### Phase 3: Verification

- [x] Task 5: Run gofmt, go test, go vet, and diff checks.
- [x] Task 6: Update README capability claims to distinguish universal adapters from model quality and provider availability.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Providers vary in OpenAI compatibility | High | Normalize common response shapes and return bounded upstream errors. |
| Arbitrary command adapters can execute local programs | High | Make them explicit opt-in configuration; do not derive commands from HTTP input. |
| Upstream credentials could leak | High | Do not include headers or API keys in model listings or error bodies. |
| “Any model” is broader than one protocol | Medium | Keep the registry contract extensible and document that each runtime needs an adapter/configuration. |
