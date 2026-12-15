#!/usr/bin/env python3
"""Pack tokenizer JSON and float32 NPZ weights into the documented EVR v1 format."""

import argparse
import json
import math
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from evr.tokenizer import ByteBPETokenizer

HEADER = struct.Struct("<4s8I2Q")
TENSOR = struct.Struct("<32sII4IQQ")
ALIGNMENT = 64
MAX_EVRBIN_BYTES = 32 << 30
MAX_METADATA_BYTES = 64 << 20
DTYPE_F32 = 1
DTYPE_I8 = 2


def align(value):
    return (value + ALIGNMENT - 1) & ~(ALIGNMENT - 1)


def load_evrbin_metadata(path):
    """Read only the .evrbin header and JSON metadata (no tensor payload allocation)."""
    path = Path(path)
    if path.stat().st_size > MAX_EVRBIN_BYTES:
        raise ValueError(".evrbin exceeds the loader size limit")
    with path.open("rb") as fh:
        header_bytes = fh.read(HEADER.size)
        if len(header_bytes) < HEADER.size:
            raise ValueError("truncated .evrbin header")
        fields = HEADER.unpack_from(header_bytes)
        magic, header_size, flags, vocab_size, hidden_size, state_size, layers, merge_count, tensor_count, metadata_size, _payload_size = fields
        if (magic != b"EVR\x01" or header_size != HEADER.size or flags != 0 or
                vocab_size < 262 or vocab_size > 1 << 20 or hidden_size <= 0 or hidden_size > 4096 or
                merge_count > vocab_size - 262 or tensor_count == 0 or tensor_count > 4096 or
                layers <= 0 or layers > 48 or metadata_size > MAX_METADATA_BYTES):
            raise ValueError("invalid .evrbin header")
        raw_meta = fh.read(metadata_size)
    if len(raw_meta) < metadata_size:
        raise ValueError("truncated .evrbin metadata")
    metadata = json.loads(raw_meta)
    if not isinstance(metadata, dict):
        raise ValueError("invalid .evrbin metadata")
    return {
        "header": {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "state_size": state_size,
            "num_layers": layers,
        },
        "metadata": metadata,
    }


def load_evrbin(path):
    path = Path(path)
    if path.stat().st_size > MAX_EVRBIN_BYTES:
        raise ValueError(".evrbin exceeds the loader size limit")
    data = path.read_bytes()
    if len(data) < HEADER.size:
        raise ValueError("truncated .evrbin header")
    fields = HEADER.unpack_from(data)
    magic, header_size, flags, vocab_size, hidden_size, state_size, layers, merge_count, tensor_count, metadata_size, payload_size = fields
    if (magic != b"EVR\x01" or header_size != HEADER.size or flags != 0 or
            vocab_size < 262 or vocab_size > 1 << 20 or hidden_size <= 0 or hidden_size > 4096 or
            merge_count > vocab_size - 262 or tensor_count == 0 or tensor_count > 4096 or
            layers <= 0 or layers > 48 or metadata_size > MAX_METADATA_BYTES):
        raise ValueError("invalid .evrbin header")
    metadata_end = header_size + metadata_size
    if metadata_end > len(data):
        raise ValueError("truncated .evrbin metadata")
    metadata = json.loads(data[header_size:metadata_end])
    if not isinstance(metadata, dict):
        raise ValueError("invalid .evrbin metadata")
    directory_start = align(metadata_end)
    directory_end = directory_start + tensor_count * TENSOR.size
    payload_start = align(directory_end)
    if payload_start > len(data) or payload_size != len(data) - payload_start:
        raise ValueError("invalid .evrbin payload size")
    tensors = {}
    ranges = []
    for index in range(tensor_count):
        entry = TENSOR.unpack_from(data, directory_start + index * TENSOR.size)
        name_bytes, dtype, rank, *rest = entry
        dimensions = rest[:4]
        offset, byte_count = rest[4:]
        if b"\0" not in name_bytes:
            raise ValueError("unterminated tensor name")
        name, _, padding = name_bytes.partition(b"\0")
        if any(padding):
            raise ValueError("invalid tensor name padding")
        name = name.decode("ascii")
        shape = tuple(dimensions[:rank])
        elements = math.prod(shape)
        elem_size = 1 if dtype == DTYPE_I8 else 4
        if (not name or name in tensors or dtype not in (DTYPE_F32, DTYPE_I8) or rank < 1 or rank > 4 or
                any(dimension <= 0 for dimension in shape) or
                any(dimensions[rank:]) or byte_count != elements * elem_size or
                offset % ALIGNMENT or offset < payload_start or
                offset + byte_count > len(data)):
            raise ValueError("invalid .evrbin tensor entry")
        ranges.append((offset, offset + byte_count))
        if dtype == DTYPE_I8:
            array = np.frombuffer(data, dtype=np.int8, count=elements, offset=offset).copy().reshape(shape)
        else:
            array = np.frombuffer(data, dtype="<f4", count=elements, offset=offset).copy().reshape(shape)
            if not np.isfinite(array).all():
                raise ValueError(f"non-finite values in tensor {name}")
        tensors[name] = array
    ranges.sort()
    if any(ranges[i][0] < ranges[i - 1][1] for i in range(1, len(ranges))):
        raise ValueError("overlapping .evrbin tensor payloads")
    architecture = metadata.get("architecture")
    tokenizer = metadata.get("tokenizer")
    names = metadata.get("tensor_names")
    num_heads = architecture.get("num_heads", 1) if isinstance(architecture, dict) else None
    head_size = architecture.get("head_size", hidden_size) if isinstance(architecture, dict) else None
    if (not isinstance(architecture, dict) or architecture.get("hidden_size") != hidden_size or
            architecture.get("state_size") != state_size or architecture.get("num_layers") != layers or
            not isinstance(num_heads, int) or not isinstance(head_size, int) or
            num_heads <= 0 or hidden_size % num_heads or head_size != hidden_size // num_heads or
            state_size != layers * num_heads * head_size * head_size):
        raise ValueError("architecture metadata does not match header")
    if not isinstance(tokenizer, dict) or tokenizer.get("format") != "evr-byte-bpe-v1":
        raise ValueError("unsupported tokenizer metadata")
    vocabulary = tokenizer.get("vocabulary")
    if not isinstance(vocabulary, list) or len(vocabulary) != vocab_size:
        raise ValueError("tokenizer vocabulary size does not match header")
    merges = tokenizer.get("merges")
    if not isinstance(merges, list) or len(merges) != merge_count:
        raise ValueError("tokenizer merge count does not match header")
    if not isinstance(names, list) or len(names) != tensor_count or not all(isinstance(name, str) for name in names):
        raise ValueError("tensor name list does not match header")
    if set(names) != set(tensors):
        raise ValueError("tensor name list does not match directory")
    return {
        "header": {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "state_size": state_size,
            "num_layers": layers,
        },
        "metadata": metadata,
        "tensors": tensors,
    }


def export_model(weights_file, tokenizer_file, output_file, hidden_size, state_size, num_layers=1, num_heads=1, force=False, quantize="fp32"):
    weights_file, tokenizer_file, output_file = map(Path, (weights_file, tokenizer_file, output_file))
    if output_file.exists() and not force:
        raise FileExistsError(f"{output_file} exists; pass --force to replace it")
    if quantize not in ("fp32", "int8"):
        raise ValueError(f"unsupported quantize mode {quantize!r}; expected 'fp32' or 'int8'")
    tokenizer = ByteBPETokenizer.load(tokenizer_file)
    # 4096 matches the loader caps (load_evrbin and kernel kMaxHiddenSize);
    # exporting beyond it writes an artifact no runtime can load.
    if (not 0 < hidden_size <= 4096 or not 1 <= num_layers <= 48 or
            not 1 <= num_heads <= hidden_size or hidden_size % num_heads):
        raise ValueError("hidden size must be <= 4096 and divisible by positive layer/head counts")
    head_size = hidden_size // num_heads
    expected_state_size = num_layers * num_heads * head_size * head_size
    if state_size != expected_state_size or state_size > 0xFFFFFFFF:
        raise ValueError("state_size must equal n_layers * n_heads * head_size squared")

    # Width-grown checkpoints normalize on the pre-expansion slice, which libevr
    # cannot represent: exporting them would serve a different function than the
    # one that was trained. The companion meta written by train.py is the record.
    meta_file = weights_file.with_suffix(".meta.json")
    if meta_file.is_file():
        try:
            sizes = json.loads(meta_file.read_text(encoding="utf-8")).get("base_hidden_sizes") or []
        except (OSError, ValueError):
            sizes = []
        split = sorted({int(size) for size in sizes if size})
        if split:
            raise ValueError(
                f"{weights_file} was trained with split RMSNorm widths {split} at "
                f"hidden_size={hidden_size}, which the native kernel cannot represent. Re-run the "
                "final chunk with --reset-norm-width (or reset_norm_width=True) so the model "
                "adopts full-width normalization, then export."
            )

    tensors = []
    ffn_hidden_size = None
    is_deltanet = False
    layer_names = set()
    with np.load(weights_file, allow_pickle=False) as archive:
        if "layers.0.mlp_gate.weight" in archive:
            ffn_hidden_size = int(archive["layers.0.mlp_gate.weight"].shape[0])
        if "layers.0.alpha_proj.weight" in archive:
            is_deltanet = True
        for name in sorted(archive.files):
            # Drop training-only Multi-Token Prediction head at export time.
            if name.startswith("mtp_proj."):
                continue
            if not name or len(name.encode("ascii", errors="strict")) > 31:
                raise ValueError(f"tensor name must be 1–31 ASCII bytes: {name!r}")
            array = np.asarray(archive[name], dtype="<f4", order="C")
            if array.ndim < 1 or array.ndim > 4 or any(size <= 0 or size > 0xFFFFFFFF for size in array.shape):
                raise ValueError(f"unsupported tensor shape for {name}: {array.shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"non-finite values in tensor {name}")
            if name == "embedding.weight":
                if array.ndim != 2 or array.shape[0] != tokenizer.vocab_size or array.shape[1] != hidden_size:
                    raise ValueError(
                        f"embedding.weight shape {array.shape} does not match vocab_size="
                        f"{tokenizer.vocab_size}, hidden_size={hidden_size}"
                    )
            if name.startswith("layers.") and name.endswith(".query.weight"):
                layer_names.add(name.split(".")[1])
                if array.ndim != 2 or array.shape[1] != hidden_size:
                    raise ValueError(f"{name} is not hidden_size-wide: {array.shape}")
            # Keep small 4-tap conv kernels and per-head gate projections in fp32 for accuracy.
            skip_int8 = (
                name.endswith((".conv_q", ".conv_k", ".conv_v", ".alpha_proj.weight", ".beta_proj.weight"))
                or array.ndim < 2
            )
            if quantize == "int8" and not skip_int8:
                base_name = name[:-7] if name.endswith(".weight") else name
                scale_name = f"{base_name}.s"
                if len(scale_name.encode("ascii", errors="strict")) > 31:
                    raise ValueError(f"scale tensor name exceeds 31 ASCII bytes: {scale_name!r}")
                max_abs = np.max(np.abs(array), axis=-1, keepdims=True)
                scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype("<f4")
                q = np.clip(np.round(array / scale), -127, 127).astype(np.int8)
                q_dims = tuple(q.shape) + (0,) * (4 - q.ndim)
                scale_1d = np.ascontiguousarray(scale.reshape(-1), dtype="<f4")
                s_dims = (scale_1d.shape[0], 0, 0, 0)
                tensors.append((name, DTYPE_I8, q_dims, q.tobytes(order="C")))
                tensors.append((scale_name, DTYPE_F32, s_dims, scale_1d.tobytes(order="C")))
            else:
                dimensions = tuple(array.shape) + (0,) * (4 - array.ndim)
                tensors.append((name, DTYPE_F32, dimensions, array.tobytes(order="C")))
    if not tensors:
        raise ValueError("weights archive contains no tensors")
    if layer_names and len(layer_names) != num_layers:
        raise ValueError(
            f"weights contain {len(layer_names)} transformer layers but the export declares "
            f"num_layers={num_layers}"
        )

    arch_meta = {
        "name": "EVR",
        "arch_version": 3 if is_deltanet else (2 if ffn_hidden_size is not None else 1),
        "hidden_size": hidden_size,
        "state_size": state_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "head_size": head_size,
        "quantize": quantize,
    }
    if is_deltanet:
        arch_meta["arch"] = "deltanet"
    if ffn_hidden_size is not None:
        arch_meta["ffn_hidden_size"] = ffn_hidden_size

    metadata = json.dumps({
        "format": "evrbin-v1",
        "architecture": arch_meta,
        "tokenizer": tokenizer.to_dict(),
        "tensor_names": [name for name, _, _, _ in tensors],
    }, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    directory_start = align(HEADER.size + len(metadata))
    payload_start = align(directory_start + len(tensors) * TENSOR.size)

    entries = []
    payload = bytearray()
    cursor = payload_start
    for name, dtype_code, dimensions, data in tensors:
        offset = align(cursor)
        payload.extend(b"\0" * (offset - cursor))
        entries.append(TENSOR.pack(
            name.encode("ascii") + b"\0",
            dtype_code,
            sum(dimension != 0 for dimension in dimensions),
            *dimensions,
            offset,
            len(data),
        ))
        payload.extend(data)
        cursor = offset + len(data)

    header = HEADER.pack(
        b"EVR\x01", HEADER.size, 0, tokenizer.vocab_size, hidden_size, state_size,
        num_layers, len(tokenizer.merges), len(tensors), len(metadata), len(payload),
    )
    directory_padding = b"\0" * (directory_start - HEADER.size - len(metadata))
    payload_padding = b"\0" * (payload_start - directory_start - len(entries) * TENSOR.size)
    output = header + metadata + directory_padding + b"".join(entries) + payload_padding + payload

    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output_file.parent, prefix=".evrbin-", delete=False) as file:
            temporary = Path(file.name)
            file.write(output)
            file.flush()
            os.fsync(file.fileno())
        if force:
            os.replace(temporary, output_file)
        else:
            os.link(temporary, output_file)
            temporary.unlink()
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return output_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("evr/model.npz"))
    parser.add_argument("--tokenizer", type=Path, default=Path("evr/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("evr/model.evrbin"))
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--state-size", type=int)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--quantize", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    head_size = args.hidden_size // args.num_heads if args.num_heads > 0 else 0
    state_size = args.state_size if args.state_size is not None else args.num_layers * args.num_heads * head_size * head_size
    try:
        output = export_model(
            args.weights, args.tokenizer, args.output, args.hidden_size,
            state_size, args.num_layers, args.num_heads, args.force, quantize=args.quantize,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
