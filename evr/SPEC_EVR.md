# EVR Architecture and `.evrbin` Format

Status: prototype specification. Nothing in this document implies trained
language-model capability.

## Architecture

EVR (Epistemic Vector-Recurrent Engine) is a small causal recurrent model
whose runtime state is fixed by architecture size, not conversation length.
For hidden width `d`, an optional fast-weight matrix has `d × d` elements:
memory is therefore `O(d²)` for a fixed model, not literally `O(1)` in model
size. Each token performs bounded recurrent updates rather than retaining a
quadratic attention cache.

At step `t`, the model projects the token representation into a query `q_t`,
key `k_t`, value `v_t`, and write gate `g_t`. A learned positive time constant
`τ_t` controls a decay `λ_t = exp(-Δt / τ_t)`, clamped to `[0, 1]`. The state
update is:

```text
r_t = M_(t-1) q_t
δ_t = g_t (v_t - r_t)
M_t = λ_t M_(t-1) + η_t (δ_t ⊗ k_t)
```

`η_t` is bounded to `[0, η_max]`; implementations must reject non-finite
updates and cap the state norm. A zero-write step is allowed. The base model
weights are immutable during inference. Optional test-time adaptation may
change only a separate bounded adapter state, with an L2 anchor to its
initial value and an explicit reset/restore operation.

The initial backend is a deterministic echo/hash placeholder, not the
architecture above. Any future model must report its actual dimensions,
training provenance, and verifier limitations. “Self-verification” means
checking candidate output against a caller-selected deterministic check; it
does not make the candidate trusted. No generated output may execute a shell
command, modify files, or invoke OS/game/OSC actions. A future verifier that
runs code needs a separate sandbox design and explicit owner approval.

## `.evrbin` v1

All integer fields are unsigned little-endian. All offsets are absolute from
the first byte of the file. The file is:

1. A fixed 52-byte `EVRBinHeader`.
2. `metadata_bytes` bytes of UTF-8 JSON. This contains the tokenizer's byte
   vocabulary, merge pairs, structural-token IDs, and architecture metadata.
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

Each `EVRTensorEntry` contains a 32-byte NUL-terminated ASCII name, `dtype`
(1 = float32), `rank` (1–4), four u32 dimensions (unused dimensions are zero),
an absolute u64 offset, and a u64 byte length. The reader verifies that the
byte length equals four times the dimension product and that entries do not
overlap.

The format is intentionally versioned and strict. It is not a claim of
cryptographic confidentiality or authenticity. A future signed format needs
a new version and a documented key-management design.
