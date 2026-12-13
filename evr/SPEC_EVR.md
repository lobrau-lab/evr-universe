# EVR Architecture and `.evrbin` Format

Status: prototype specification. Nothing in this document implies trained
language-model capability.

## Architecture

EVR (Epistemic Vector-Recurrent Engine) is a causal recurrent model whose
runtime state is fixed by architecture size, not conversation length. Hidden
width `d` is divided into `h` heads of width `d_h = d / h`, with `l` recurrent
layers. Each layer/head owns a `d_h × d_h` fast-weight matrix, so recurrent
state is `l × h × d_h²` floats, independent of sequence length (but not
literally `O(1)` in model size). Each token performs bounded recurrent updates
rather than retaining a quadratic attention cache.

Each layer RMS-normalizes its input over the full `hidden_size` and projects it
into per-head queries
`q_(t,l,h)`, keys `k_(t,l,h)`, values `v_(t,l,h)`, write gates `g_(t,l,h)`, and
positive time constants `τ_(t,l,h)`. The decay
`λ = exp(-1 / τ)`, clamped to `[0, 1]`, controls the state update:

```text
r_(t,l,h) = M_(t-1,l,h) q_(t,l,h)
δ_(t,l,h) = g_(t,l,h) (v_(t,l,h) - r_(t,l,h))
M_(t,l,h) = λ_(t,l,h) M_(t-1,l,h) +
            η_(t,l,h) (δ_(t,l,h) ⊗ k_(t,l,h))
```

`η` is bounded to `[0, 0.1]`; implementations reject non-finite updates and
clamp state values to `[-1, 1]`. A zero-write step is allowed. The base model
weights are immutable during inference. Optional test-time adaptation may
change only a separate bounded adapter state, with an L2 anchor to its
initial value and an explicit reset/restore operation.

The server requires a native `.evrbin` model (`EVR_MODEL_PATH`, built with the
`evr` tag); the deterministic echo backend exists only as a test double. Any
model must report its actual dimensions, training provenance, and verifier
limitations. “Self-verification” means checking candidate output against a
caller-selected deterministic check; it does not make the candidate trusted.
No generated output may execute a shell command, modify files, or invoke
OS/game/OSC actions. Code that a verifier does run executes only inside the
macOS `sandbox-exec` profile in `evr/verifier.py` (no network, no reads under
`/Users`, writes confined to a temp dir); when that profile is not enforced by
the host, verification fails closed instead of running unsandboxed.

Width-grown checkpoints may normalize on the pre-expansion slice
(`base_hidden_size` per layer). That function cannot be represented by the
native kernel, so `export_evrbin` refuses it; a checkpoint must adopt
full-width normalization (`--reset-norm-width`) before it can be exported.

## `.evrbin` v1

All integer fields are unsigned little-endian. All offsets are absolute from
the first byte of the file. The file is:

1. A fixed 52-byte `EVRBinHeader`.
2. `metadata_bytes` bytes of UTF-8 JSON. This contains the tokenizer's byte
   vocabulary, merge pairs, structural-token IDs, and architecture metadata,
   including `hidden_size`, `num_layers`, `num_heads`, and `head_size`.
3. Zero padding to the next 64-byte boundary.
4. `tensor_count` fixed 72-byte `EVRTensorEntry` records.
5. Zero padding to the next 64-byte boundary.
6. Tensor payloads. Version 1 accepts only finite little-endian float32
   tensors; each tensor offset is 64-byte aligned.

`EVRBinHeader` fields, in order: four-byte magic `EVR\x01`; `header_bytes`
(52); `flags` (0); `vocab_size`; `hidden_size`; `state_size`; `num_layers`;
`num_merges`; `tensor_count`; `metadata_bytes` (u64); and `payload_bytes`
(u64, the span from the aligned payload start through the last tensor byte).
Unknown flags, invalid dimensions, integer overflow, out-of-file offsets,
overlapping tensors, non-finite tensor values, or a mismatched magic/version
must be rejected.

For multi-head models, `state_size = num_layers × num_heads × head_size²` and
`hidden_size = num_heads × head_size`. Readers continue to treat older metadata
without `num_heads` as the original single-head layout.

Each `EVRTensorEntry` contains a 32-byte NUL-terminated ASCII name, `dtype`
(1 = float32), `rank` (1–4), four u32 dimensions (unused dimensions are zero),
an absolute u64 offset, and a u64 byte length. The reader verifies that the
byte length equals four times the dimension product and that entries do not
overlap.

The format is intentionally versioned and strict. It is not a claim of
cryptographic confidentiality or authenticity. A future signed format needs
a new version and a documented key-management design.
