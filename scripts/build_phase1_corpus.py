#!/usr/bin/env python3
"""Build a local, prompt-only Phase 1 corpus from existing research assets.

The generated token files contain workload inputs only and should stay under
the repository's ignored traces/ directory. This script never reads scoring
keys, HumanEval solutions/tests, model weights, or run outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHUNK_TOKENS = 1400
MINIMUM_PREFILL_POSITIONS = 100_000
STRATA_CODE_FILES = (
    "engine/tests/prefill/fused_tile_rule_test.cpp",
    "engine/tests/prefill/qsa_two_pass_test.cpp",
    "engine/tests/prefill/equal_cut_rule_test.cpp",
)


@dataclass(frozen=True)
class Record:
    source_id: str
    group_id: str
    split: str
    domain: str
    text: str
    prewrapped: bool = False


def domain_for(category: str, subcategory: str = "") -> str:
    label = f"{category} {subcategory}".lower().replace("-", "_")
    if any(word in label for word in ("agentic", "tool", "function_call")):
        return "agentic_workflow"
    if "debug" in label or "bug" in label:
        return "debugging"
    if any(word in label for word in ("math", "logic", "reasoning", "fact")):
        return "mathematical_reasoning"
    if any(word in label for word in ("long_context", "retrieval", "document")):
        return "long_document"
    if any(word in label for word in ("code", "coding", "program")):
        return "coding"
    if "chat" in label or "conversation" in label:
        return "conversation"
    return "general"


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error


def source_records(strata_root: Path, compression_root: Path) -> list[Record]:
    records: list[Record] = []
    wsp_root = compression_root / "WSP-Qwen-Strata"

    domain_prompts = json.loads(
        (compression_root / "captures/wsp_domain_prompts.json").read_text(
            encoding="utf-8"
        )
    )
    for group, values in domain_prompts.items():
        split = "development" if group.startswith("cal-") else "validation"
        category = group.removeprefix("cal-").removeprefix("val-")
        if isinstance(values, dict):
            for name, text in values.items():
                records.append(
                    Record(
                        f"captures/wsp_domain_prompts.json#{group}/{name}",
                        f"wsp-domain:{group}/{name}",
                        split,
                        domain_for(category),
                        text,
                    )
                )
        elif isinstance(values, str):
            records.append(
                Record(
                    f"captures/wsp_domain_prompts.json#{group}",
                    f"wsp-domain:{group}",
                    split,
                    domain_for(category),
                    values,
                )
            )

    layer13_prompts = json.loads(
        (compression_root / "captures/wsp_layer13_prompts.json").read_text(
            encoding="utf-8"
        )
    )
    for group, text in layer13_prompts.items():
        split = "development" if group.startswith("train-") else "heldout"
        records.append(
            Record(
                f"captures/wsp_layer13_prompts.json#{group}",
                f"wsp-layer13:{group}",
                split,
                "coding",
                text,
            )
        )

    for scope in ("manifests", "phase3/manifests", "phase4/manifests"):
        directory = wsp_root / scope
        for path in sorted(directory.glob("*.jsonl")):
            for item in load_jsonl(path):
                task_id = str(item.get("task_id", f"{path.stem}-{len(records)}"))
                split = str(item.get("split", path.stem))
                records.append(
                    Record(
                        f"WSP-Qwen-Strata/{scope}/{path.name}#{task_id}",
                        f"wsp-task:{task_id}",
                        split,
                        domain_for(
                            str(item.get("category", "")),
                            str(item.get("subcategory", item.get("family", ""))),
                        ),
                        str(item.get("prompt", "")),
                    )
                )

    for filename in ("HumanEval.jsonl", "wsp_heldout_code.jsonl"):
        for item in load_jsonl(compression_root / filename):
            task_id = str(item.get("task_id", f"{filename}-{len(records)}"))
            records.append(
                Record(
                    f"{filename}#{task_id}",
                    f"heldout-task:{filename}:{task_id}",
                    "heldout",
                    "coding",
                    str(item.get("prompt", "")),
                )
            )

    profile_corpus = json.loads(
        (strata_root / "tools/bench/profile_corpus.json").read_text(
            encoding="utf-8"
        )
    )
    for index, item in enumerate(profile_corpus):
        records.append(
            Record(
                f"tools/bench/profile_corpus.json#{index}",
                "repository:strata-unified",
                "development",
                domain_for(str(item.get("d", "general"))),
                f"[{item.get('d', 'general')}] {item.get('p', '')}",
            )
        )

    records.append(
        Record(
            "engine/tests/qwen4/data/doc_corpus.txt",
            "repository:strata-unified",
            "development",
            "long_document",
            (
                strata_root / "engine/tests/qwen4/data/doc_corpus.txt"
            ).read_text(encoding="utf-8"),
        )
    )

    conversations = json.loads(
        (strata_root / "terminal/serve/chat_golden.json").read_text(
            encoding="utf-8"
        )
    )
    for item in conversations:
        messages = item.get("messages", [])
        rendered = item.get("rendered", "")
        if len(messages) > 1 and rendered:
            name = str(item.get("name", f"conversation-{len(records)}"))
            records.append(
                Record(
                    f"terminal/serve/chat_golden.json#{name}",
                    "repository:strata-unified",
                    "development",
                    "conversation",
                    str(rendered),
                    prewrapped=True,
                )
            )

    for relative_path in STRATA_CODE_FILES:
        path = strata_root / relative_path
        records.append(
            Record(
                relative_path,
                "repository:strata-unified",
                "development",
                "coding",
                path.read_text(encoding="utf-8"),
            )
        )

    return records


def source_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def deduplicate_records(records: list[Record]) -> tuple[list[Record], list[tuple[str, str, str]]]:
    unique: list[Record] = []
    kept_by_hash: dict[str, Record] = {}
    removed: list[tuple[str, str, str]] = []

    for record in records:
        normalized_text = record.text.strip()
        if not normalized_text:
            continue
        digest = source_hash(normalized_text)
        previous = kept_by_hash.get(digest)
        if previous is None:
            normalized = Record(
                record.source_id,
                record.group_id,
                record.split,
                record.domain,
                normalized_text,
                record.prewrapped,
            )
            kept_by_hash[digest] = normalized
            unique.append(normalized)
            continue

        if previous.split == record.split:
            removed.append((digest, record.source_id, "exact-duplicate-same-split"))
            continue

        if (
            previous.split == "development"
            and record.split == "validation"
            and previous.source_id.startswith(
                "captures/wsp_domain_prompts.json#cal-"
            )
            and record.source_id.startswith(
                "captures/wsp_domain_prompts.json#val-"
            )
        ):
            removed.append(
                (digest, record.source_id, "duplicate-of-development-calibration")
            )
            continue

        raise ValueError(
            "exact prompt appears in multiple splits; resolve before use: "
            f"{previous.source_id} ({previous.split}) and "
            f"{record.source_id} ({record.split})"
        )

    return unique, removed


def token_hash(token_ids: list[int]) -> str:
    payload = b"".join(struct.pack("<I", token_id) for token_id in token_ids)
    return hashlib.sha256(payload).hexdigest()


def build(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.strata_root / "terminal/tools"))
    try:
        import collect_profile_traces
    except ImportError as error:
        raise RuntimeError(
            "the Strata tokenizer loader could not be imported from --strata-root"
        ) from error

    tokenizer = collect_profile_traces.load_tokenizer(args.tokenizer_dir)
    records, removed = deduplicate_records(
        source_records(args.strata_root, args.compression_root)
    )
    user_prefix = tokenizer.encode("<|im_start|>user\n", parse_special=True)
    user_suffix = tokenizer.encode(
        "<|im_end|>\n<|im_start|>assistant\n", parse_special=True
    )
    seen_tokens: dict[str, tuple[str, str]] = {}
    group_splits: dict[str, str] = {}
    manifest_rows: list[dict[str, Any]] = []
    split_positions: Counter[str] = Counter()
    domain_positions: Counter[str] = Counter()

    for record in records:
        prior_group_split = group_splits.setdefault(record.group_id, record.split)
        if prior_group_split != record.split:
            raise ValueError(
                f"group {record.group_id} crosses splits "
                f"({prior_group_split}, {record.split})"
            )
        content_ids = tokenizer.encode(record.text, parse_special=True)
        if not content_ids:
            continue
        chunks = [
            content_ids[start : start + CHUNK_TOKENS]
            for start in range(0, len(content_ids), CHUNK_TOKENS)
        ]
        for chunk_index, content_chunk in enumerate(chunks):
            token_ids = (
                list(content_chunk)
                if record.prewrapped
                else [*user_prefix, *content_chunk, *user_suffix]
            )
            digest = token_hash(token_ids)
            prior = seen_tokens.get(digest)
            sample_id = f"sample-{len(manifest_rows) + 1:05d}"
            source_id = (
                record.source_id
                if len(chunks) == 1
                else f"{record.source_id}#chunk-{chunk_index:04d}"
            )
            if prior is not None:
                prior_split, prior_source = prior
                if prior_split != record.split:
                    raise ValueError(
                        "identical token sequence appears in multiple splits: "
                        f"{prior_source} ({prior_split}) and "
                        f"{source_id} ({record.split})"
                    )
                removed.append((digest, source_id, "exact-token-duplicate"))
                continue
            seen_tokens[digest] = (record.split, source_id)

            token_path = args.output_dir / f"{sample_id}.tok"
            token_path.write_text(",".join(str(value) for value in token_ids))
            positions = max(0, len(token_ids) - 1)
            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "source_id": source_id,
                    "group_id": record.group_id,
                    "split": record.split,
                    "domain": record.domain,
                    "input_tokens": len(token_ids),
                    "prefill_positions": positions,
                    "token_sha256": digest,
                    "token_file": token_path.name,
                }
            )
            split_positions[record.split] += positions
            domain_positions[record.domain] += positions

    total_positions = sum(row["prefill_positions"] for row in manifest_rows)
    if total_positions < args.minimum_prefill_positions:
        raise ValueError(
            f"only {total_positions} prefill positions; need "
            f"{args.minimum_prefill_positions}"
        )

    with (args.output_dir / "manifest.tsv").open("w", encoding="utf-8") as stream:
        columns = (
            "sample_id",
            "source_id",
            "group_id",
            "split",
            "domain",
            "input_tokens",
            "prefill_positions",
            "token_sha256",
            "token_file",
        )
        stream.write("\t".join(columns) + "\n")
        for row in manifest_rows:
            stream.write("\t".join(str(row[column]) for column in columns) + "\n")

    with (args.output_dir / "deduplicated.tsv").open(
        "w", encoding="utf-8"
    ) as stream:
        stream.write("sha256\tdropped_source_id\treason\n")
        for digest, source_id, reason in removed:
            stream.write(f"{digest}\t{source_id}\t{reason}\n")

    print(f"unique input samples: {len(manifest_rows)}")
    print(f"prefill positions: {total_positions}")
    for split, count in sorted(split_positions.items()):
        print(f"split {split}: {count} prefill positions")
    for domain, count in sorted(domain_positions.items()):
        print(f"domain {domain}: {count} prefill positions")
    print(f"excluded exact duplicates: {len(removed)}")
    print("raw text and absolute source paths are not written to the output directory")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata-root", type=Path, required=True)
    parser.add_argument("--compression-root", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("traces/phase1/corpus-v1"),
        help="new output directory; it must not already exist",
    )
    parser.add_argument(
        "--minimum-prefill-positions",
        type=int,
        default=MINIMUM_PREFILL_POSITIONS,
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        raise SystemExit(build(parse_args()))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"corpus build failed: {error}", file=sys.stderr)
        raise SystemExit(1)
