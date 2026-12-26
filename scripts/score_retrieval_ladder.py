#!/usr/bin/env python3
"""Validate exact planted-fact prompts and score direct-CLI retrieval logs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

END_TOKENS = {"<|im_end|>", "<|endoftext|>", "<|fim_suffix|>"}


def load_tokenizer(strata_tools: Path, tokenizer_dir: Path):
    sys.path.insert(0, str(strata_tools))
    try:
        import collect_profile_traces
    except ImportError as error:
        raise RuntimeError("could not import Strata's local tokenizer loader") from error
    return collect_profile_traces.load_tokenizer(tokenizer_dir)


def validate_prompt(row: dict[str, str], prompt_path: Path, tokenizer) -> None:
    ids = [int(value) for value in prompt_path.read_text(encoding="utf-8").split(",")]
    if len(ids) != int(row["context_tokens"]):
        raise ValueError(f"{prompt_path}: prompt token count differs from manifest")
    digest = hashlib.sha256(
        b"".join(token.to_bytes(4, "little", signed=False) for token in ids)
    ).hexdigest()
    if digest != row["token_sha256"]:
        raise ValueError(f"{prompt_path}: token hash differs from manifest")
    needle = tokenizer.encode(" " + row["answer_code"], parse_special=True)
    offset = int(row["needle_code_token_offset"])
    if ids[offset : offset + len(needle)] != needle:
        raise ValueError(f"{prompt_path}: planted code does not match its manifest offset")
    if sum(
        ids[index : index + len(needle)] == needle
        for index in range(len(ids) - len(needle) + 1)
    ) != 1:
        raise ValueError(f"{prompt_path}: planted code token sequence is not unique")


def decoded_answer(log_text: str, tokenizer) -> tuple[str | None, bool]:
    output_line = next(
        (line for line in log_text.splitlines() if line.startswith("output  :")), None
    )
    if output_line is None:
        return None, False
    ids = [int(value) for value in output_line.partition(":")[2].split()]
    answer_ids: list[int] = []
    for token_id in ids:
        if not 0 <= token_id < len(tokenizer.tokens):
            raise ValueError(f"output token ID {token_id} is outside the tokenizer")
        if tokenizer.tokens[token_id] in END_TOKENS:
            break
        answer_ids.append(token_id)
    return tokenizer.decode(answer_ids).strip(), True


def score(args: argparse.Namespace) -> int:
    tokenizer = load_tokenizer(args.strata_tools, args.tokenizer_dir)
    with args.manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    expected_cases = {
        (length, depth)
        for length in (16_384, 65_536, 131_072, 250_000)
        for depth in (10, 50, 90)
    }
    actual_cases = [
        (int(row["context_tokens"]), int(row["needle_depth_percent"])) for row in rows
    ]
    if len(actual_cases) != 12 or set(actual_cases) != expected_cases:
        raise ValueError("manifest must contain exactly one case for each ladder length/depth")

    counts: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    all_passed = True
    print("case_id\tcontext_tokens\tdepth_percent\tstatus")
    for row in rows:
        prompt_path = args.results_dir / row["token_file"]
        validate_prompt(row, prompt_path, tokenizer)
        log_path = args.results_dir / f"{row['case_id']}.log"
        if not log_path.exists():
            status = "MISSING_LOG"
        else:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            expected_prefill = int(row["context_tokens"]) - 1
            prefill_ok = f"prefill {expected_prefill} tokens" in text
            overflow = "OVERFLOW" in text
            answer, output_present = decoded_answer(text, tokenizer)
            lower_text = text.lower()
            runtime_error = any(
                marker in lower_text
                for marker in (
                    "launch failure",
                    "no devices were found",
                    "cannot pin",
                    "cuda error",
                    "unknown error",
                )
            )
            if overflow:
                status = "KV_OVERFLOW"
            elif runtime_error and not prefill_ok and not output_present:
                status = "RUNTIME_ERROR"
            elif not prefill_ok:
                status = "PREFILL_MISMATCH"
            elif not output_present:
                status = "MISSING_OUTPUT"
            elif answer != row["answer_code"]:
                status = "RETRIEVAL_FAIL"
            else:
                status = "PASS"

        length = int(row["context_tokens"])
        counts[length][1] += 1
        counts[length][0] += status == "PASS"
        all_passed = all_passed and status == "PASS"
        print(
            f"{row['case_id']}\t{length}\t{row['needle_depth_percent']}\t{status}"
        )
    print("summary_context_tokens\tpassed\tcases")
    for length in sorted(counts):
        passed, cases = counts[length]
        print(f"{length}\t{passed}\t{cases}")
    return 0 if all_passed or not args.require_complete else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--strata-tools", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="return a failure status unless every case passes",
    )
    return score(parser.parse_args())


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"retrieval scoring failed: {error}", file=sys.stderr)
        raise SystemExit(2)
