#!/usr/bin/env python3
"""Convert a STRATA_DBG_FEAT prefill dump to Strata's prompt route-override format."""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path
from typing import BinaryIO, Iterator

MAX_BATCH_BYTES = 64 * 1024 * 1024
MAX_TOKENS_PER_BATCH = 131_072
CONVERT_CHUNK_VALUES = 8_192


def read_exact(stream: BinaryIO, size: int, description: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"truncated {description}: expected {size} bytes, got {len(data)}")
    return data


def prefill_batches(
    path: Path, top_k: int, hidden_size: int
) -> Iterator[tuple[int, int, int, bytes, bytes]]:
    next_position: dict[int, int] = {}
    with path.open("rb") as source:
        batch_index = 0
        while True:
            header = source.read(16)
            if not header:
                return
            if len(header) != 16:
                raise ValueError(f"batch {batch_index}: truncated 16-byte header")
            layer, position, rows, flags = struct.unpack("<4i", header)
            if layer < 0 or position < 0:
                raise ValueError(f"batch {batch_index}: negative layer or position")
            if not 1 <= rows <= MAX_TOKENS_PER_BATCH:
                raise ValueError(f"batch {batch_index}: invalid token count {rows}")
            if flags & ~1:
                raise ValueError(f"batch {batch_index}: unknown flags {flags:#x}")

            route_values = rows * top_k
            route_bytes = route_values * 2
            feature_bytes = rows * hidden_size * 2 if flags & 1 else 0
            if route_bytes * 2 + feature_bytes > MAX_BATCH_BYTES:
                raise ValueError(f"batch {batch_index}: payload exceeds 64 MiB")

            expected = next_position.setdefault(layer, 0)
            if position != expected:
                raise ValueError(
                    f"batch {batch_index}: layer {layer} expected position "
                    f"{expected}, found {position}"
                )
            next_position[layer] = expected + rows

            ids = read_exact(source, route_bytes, f"batch {batch_index} expert IDs")
            weights = read_exact(source, route_bytes, f"batch {batch_index} BF16 weights")
            if feature_bytes:
                read_exact(source, feature_bytes, f"batch {batch_index} router features")

            yield layer, position, rows, ids, weights
            batch_index += 1


def write_i32_ids(destination: BinaryIO, ids: bytes) -> None:
    count = len(ids) // 2
    for start in range(0, count, CONVERT_CHUNK_VALUES):
        chunk_count = min(CONVERT_CHUNK_VALUES, count - start)
        values = struct.unpack_from(f"<{chunk_count}H", ids, start * 2)
        destination.write(struct.pack(f"<{chunk_count}i", *values))


def write_f32_weights(destination: BinaryIO, weights_bf16: bytes, batch_index: int) -> None:
    count = len(weights_bf16) // 2
    for start in range(0, count, CONVERT_CHUNK_VALUES):
        chunk_count = min(CONVERT_CHUNK_VALUES, count - start)
        values = struct.unpack_from(f"<{chunk_count}H", weights_bf16, start * 2)
        output = bytearray(chunk_count * 4)
        for index, bits in enumerate(values):
            value = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
            if not math.isfinite(value):
                raise ValueError(
                    f"batch {batch_index}: non-finite BF16 route weight at value {start + index}"
                )
            struct.pack_into("<f", output, index * 4, value)
        destination.write(output)


def convert(input_path: Path, output_path: Path, top_k: int, hidden_size: int) -> tuple[int, int]:
    if not 1 <= top_k <= 64:
        raise ValueError("top-k must be between 1 and 64")
    if not 1 <= hidden_size <= 65_536:
        raise ValueError("hidden size must be between 1 and 65536")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must differ")

    batches = 0
    route_values = 0
    created = False
    try:
        with output_path.open("xb") as destination:
            created = True
            for layer, position, rows, ids, weights in prefill_batches(
                input_path, top_k, hidden_size
            ):
                destination.write(struct.pack("<3i", layer, position, rows))
                write_i32_ids(destination, ids)
                write_f32_weights(destination, weights, batches)
                batches += 1
                route_values += rows * top_k
            if batches == 0:
                raise ValueError("input trace contains no prefill batches")
    except Exception:
        if created:
            output_path.unlink(missing_ok=True)
        raise
    return batches, route_values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="STRATA_DBG_FEAT prefill dump")
    parser.add_argument("output", type=Path, help="new local route-override output file")
    parser.add_argument("top_k", type=int)
    parser.add_argument("hidden_size", type=int)
    args = parser.parse_args()
    try:
        batches, route_values = convert(args.input, args.output, args.top_k, args.hidden_size)
    except (OSError, ValueError, struct.error) as error:
        parser.error(str(error))
    print(f"converted {batches} aligned prefill batches ({route_values} route values)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
