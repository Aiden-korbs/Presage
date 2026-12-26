#!/usr/bin/env python3
"""Estimate expert-payload reuse from selected STRATA_DBG_FEAT traces.

This is an offline LRU sensitivity model, not a Strata cache or residency
measurement. It follows trace-record order and resets the cache for each input.
"""

from __future__ import annotations

import argparse
import csv
import struct
import sys
from collections import OrderedDict
from pathlib import Path

from prefill_to_route_override import prefill_batches


def expert_payloads(path: Path, expected_layers: int) -> dict[int, int]:
    payloads: dict[int, int] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 5:
            raise ValueError(f"{path}:{line_number}: expected at least five fields")
        layer, payload = int(fields[0]), int(fields[4])
        if layer in payloads or layer < 0 or payload <= 0:
            raise ValueError(f"{path}:{line_number}: duplicate layer or invalid payload")
        payloads[layer] = payload
    expected = set(range(expected_layers))
    if set(payloads) != expected:
        raise ValueError(
            f"expert manifest layers differ: expected {expected_layers} contiguous layers, "
            f"found {len(payloads)}"
        )
    return payloads


def simulate_sample(
    trace_path: Path,
    expected_positions: int,
    payloads: dict[int, int],
    top_k: int,
    hidden_size: int,
    expert_count: int,
    budgets: list[int],
) -> tuple[int, dict[int, int], int, int]:
    caches = {budget: OrderedDict[tuple[int, int], int]() for budget in budgets}
    cache_bytes = dict.fromkeys(budgets, 0)
    misses = dict.fromkeys(budgets, 0)
    positions_by_layer = dict.fromkeys(payloads, 0)
    expert_union = {layer: set() for layer in payloads}

    for layer, _start, rows, ids, _weights in prefill_batches(
        trace_path, top_k=top_k, hidden_size=hidden_size
    ):
        if layer not in payloads:
            raise ValueError(f"{trace_path}: layer {layer} is absent from the expert manifest")
        positions_by_layer[layer] += rows
        expert_size = payloads[layer]
        for row in range(rows):
            row_ids = struct.unpack_from(f"<{top_k}H", ids, row * top_k * 2)
            if any(expert >= expert_count for expert in row_ids):
                raise ValueError(f"{trace_path}: expert ID outside 0..{expert_count - 1}")
            if len(set(row_ids)) != top_k:
                raise ValueError(f"{trace_path}: repeated expert in a top-{top_k} row")
            expert_union[layer].update(row_ids)
            for expert in row_ids:
                key = (layer, expert)
                for budget in budgets:
                    cache = caches[budget]
                    if key in cache:
                        cache.move_to_end(key)
                        continue
                    misses[budget] += expert_size
                    if expert_size > budget:
                        continue
                    while cache_bytes[budget] + expert_size > budget:
                        _, evicted_size = cache.popitem(last=False)
                        cache_bytes[budget] -= evicted_size
                    cache[key] = expert_size
                    cache_bytes[budget] += expert_size

    if set(positions_by_layer.values()) != {expected_positions}:
        raise ValueError(
            f"{trace_path}: expected {expected_positions} positions in each layer, "
            f"found {positions_by_layer}"
        )
    cold_bytes = sum(
        positions_by_layer[layer] * top_k * expert_size
        for layer, expert_size in payloads.items()
    )
    union_experts = sum(len(experts) for experts in expert_union.values())
    union_bytes = sum(
        len(expert_union[layer]) * expert_size
        for layer, expert_size in payloads.items()
    )
    return cold_bytes, misses, union_experts, union_bytes


def run(args: argparse.Namespace) -> None:
    payloads = expert_payloads(args.native_experts, args.layers)
    budgets = [round(value * 1024**3) for value in args.budgets_gib]
    if not budgets or any(value <= 0 for value in budgets):
        raise ValueError("cache budgets must be positive")
    if len(set(budgets)) != len(budgets):
        raise ValueError("cache budgets must be unique")
    samples = list(
        csv.DictReader(args.selection.open(encoding="utf-8", newline=""), delimiter="\t")
    )
    if not samples:
        raise ValueError("selection manifest is empty")

    totals = {budget: [0, 0] for budget in budgets}
    print(
        "sample_id\tbudget_gib\tpositions\tcold_payload_bytes\tlru_miss_bytes\t"
        "lru_reduction_pct\tunion_experts\tunion_payload_bytes\tunion_reduction_pct"
    )
    for sample in samples:
        positions = int(sample["prefill_positions"])
        trace_path = args.trace_dir / f"{sample['sample_id']}.feat"
        cold, misses, union_experts, union_bytes = simulate_sample(
            trace_path,
            positions,
            payloads,
            args.top_k,
            args.hidden_size,
            args.experts,
            budgets,
        )
        for budget in budgets:
            totals[budget][0] += cold
            totals[budget][1] += misses[budget]
            print(
                f"{sample['sample_id']}\t{budget / 1024**3:g}\t{positions}\t{cold}\t"
                f"{misses[budget]}\t{100 * (1 - misses[budget] / cold):.2f}\t"
                f"{union_experts}\t{union_bytes}\t{100 * (1 - union_bytes / cold):.2f}"
            )

    for budget in budgets:
        cold, miss = totals[budget]
        print(
            f"ALL\t{budget / 1024**3:g}\t-\t{cold}\t{miss}\t"
            f"{100 * (1 - miss / cold):.2f}\t-\t-\t-"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--native-experts", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument(
        "--budgets-gib",
        type=float,
        nargs="+",
        default=[0.5, 1, 2, 4, 6, 8, 10],
    )
    args = parser.parse_args()
    if args.layers <= 0 or args.experts <= 0:
        parser.error("layers and experts must be positive")
    if not 1 <= args.top_k <= args.experts:
        parser.error("top-k must be in 1..experts")
    if args.hidden_size <= 0:
        parser.error("hidden size must be positive")
    try:
        run(args)
    except (OSError, ValueError, struct.error) as error:
        print(f"expert LRU simulation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
