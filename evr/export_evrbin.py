#!/usr/bin/env python3
"""Pack tokenizer JSON and float32 NPZ weights into the documented EVR v1 format."""

import argparse
import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from evr.tokenizer import ByteBPETokenizer

HEADER = struct.Struct("<4s8I2Q")
TENSOR = struct.Struct("<32sII4IQQ")
ALIGNMENT = 64


def align(value):
    return (value + ALIGNMENT - 1) & ~(ALIGNMENT - 1)


def export_model(weights_file, tokenizer_file, output_file, hidden_size, state_size, num_layers=1, force=False):
    weights_file, tokenizer_file, output_file = map(Path, (weights_file, tokenizer_file, output_file))
    if output_file.exists() and not force:
        raise FileExistsError(f"{output_file} exists; pass --force to replace it")
    tokenizer = ByteBPETokenizer.load(tokenizer_file)
    if not 0 < hidden_size <= 0xFFFFFFFF or state_size != hidden_size * hidden_size or num_layers != 1:
        raise ValueError("EVR v1 requires one layer and state_size == hidden_size squared")

    tensors = []
    with np.load(weights_file, allow_pickle=False) as archive:
        for name in sorted(archive.files):
            if not name or len(name.encode("ascii", errors="strict")) > 31:
                raise ValueError(f"tensor name must be 1–31 ASCII bytes: {name!r}")
            array = np.asarray(archive[name], dtype="<f4", order="C")
            if array.ndim < 1 or array.ndim > 4 or any(size <= 0 or size > 0xFFFFFFFF for size in array.shape):
                raise ValueError(f"unsupported tensor shape for {name}: {array.shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"non-finite values in tensor {name}")
            dimensions = tuple(array.shape) + (0,) * (4 - array.ndim)
            tensors.append((name, dimensions, array.tobytes(order="C")))
    if not tensors:
        raise ValueError("weights archive contains no tensors")

    metadata = json.dumps({
        "format": "evrbin-v1",
        "architecture": {
            "name": "EVR",
            "hidden_size": hidden_size,
            "state_size": state_size,
            "num_layers": num_layers,
        },
        "tokenizer": tokenizer.to_dict(),
        "tensor_names": [name for name, _, _ in tensors],
    }, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    directory_start = align(HEADER.size + len(metadata))
    payload_start = align(directory_start + len(tensors) * TENSOR.size)

    entries = []
    payload = bytearray()
    cursor = payload_start
    for name, dimensions, data in tensors:
        offset = align(cursor)
        payload.extend(b"\0" * (offset - cursor))
        entries.append(TENSOR.pack(
            name.encode("ascii") + b"\0",
            1,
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
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--state-size", type=int, required=True)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        output = export_model(
            args.weights, args.tokenizer, args.output, args.hidden_size,
            args.state_size, args.num_layers, args.force,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
