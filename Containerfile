# EVRverse — CPU/arm64 tooling & isolated agent sandbox (M5 Mac, linux/arm64).
#
# The native inference stack — evrd, MLX, the Metal shaders in evr/, the ANE
# routers, mlx_provider.py — runs on the host, NOT here. This image is only for
# reproducible Python + Go + Rust build/test tooling and sandboxed agents, so it
# is deliberately lean: no mlx, no Metal, no CUDA, no dopamine requirements.txt.
#
# Covers: evr-universe (Go 1.22 + Python), local-spark-agent (Rust 2021),
#         Nova-Claw / gpt-oss-finetuning / umep / EVR-OSS (Python).
#
# Build (on the M5, arm64):
#   podman build --platform linux/arm64 -t evrverse/tooling .
# Run — bind-mount the repo; use :ro for audits/evals:
#   podman run --rm -it -v "$PWD:/workspace" evrverse/tooling

# Toolchain stages (multi-arch; arm64 on the M5).
FROM golang:1.22.12-bookworm AS go
FROM rust:1.100.1 AS rust

# Final image: Python tooling, Go + Rust copied in.
FROM python:3.12-slim

COPY --from=go /usr/local/go /usr/local/go
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup

ENV PATH="/usr/local/go/bin:/usr/local/cargo/bin:${PATH}" \
    RUSTUP_HOME="/usr/local/rustup" \
    CARGO_HOME="/usr/local/cargo"

# Build deps (cgo in server/*_cgo.go needs gcc; Rust needs a linker; git for
# vendored tooling; libsqlite3-dev for local-spark-agent's FTS5 FFI).
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git build-essential libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/*

# The builder uid must match the host user so bind-mounted repos are writable.
# macOS's first user is 501; Linux hosts override with --build-arg BUILDER_UID=1000.
ARG BUILDER_UID=501

# Run unprivileged. Keep ~/.evr/auth_token (0600) and providers.json out of
# image layers and ENV; mount them read-only at run time when required.
# chown cargo so the non-root user can populate the crates registry.
RUN useradd --create-home --uid ${BUILDER_UID} builder \
    && chown -R builder:builder /usr/local/cargo
USER builder
WORKDIR /workspace

CMD ["bash"]
