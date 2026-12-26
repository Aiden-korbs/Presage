# Phase 1 corpus method

The local corpus builder is `scripts/build_phase1_corpus.py`. It makes
pretokenized inputs under the ignored `traces/phase1/corpus-v1/` directory and
does not place prompt text, generated token IDs, model data, or host paths in
Git.

Example, with the source checkout locations supplied by the operator:

```sh
python3 scripts/build_phase1_corpus.py \
  --strata-root /path/to/Strata-unified \
  --compression-root /path/to/qwen4-compression \
  --tokenizer-dir /path/to/pack/tokenizer
```

The output manifest records logical source IDs, split/group labels, token
counts, and token hashes. Each input is at most 1,400 content tokens plus chat
markers; the builder reports effective prefill positions as input-token count
minus one, matching the reference CLI's prefill behavior.

## Sources and split rules

- Use prompt fields only from the existing WSP manifests and code-task files.
  Scoring keys, HumanEval canonical solutions, and tests are never read.
- Preserve WSP `development`, `validation`, and `heldout` labels. HumanEval and
  the separate held-out code prompts remain held out.
- Keep each WSP task and HumanEval task together by task ID. The local Strata
  repository's selected code tests, document fixture, profile prompts, and
  conversation fixtures share one repository group in development.
- Keep document chunks together under their source document/repository group;
  chunks are non-overlapping and never assigned to different splits.
- Exact prompt duplicates are dropped. Four calibration/validation prompt
  duplicates in the local domain-prompt file are retained only in development;
  the duplicate validation copies are logged in the local deduplication file.
- Multi-turn material is limited to synthetic Strata chat-template test
  fixtures. No private or user conversation history is included.

These rules prevent cross-split duplication within this collected workload;
they do not establish whether public benchmark prompts appeared in the base
model's pretraining data. Any later training/evaluation use must preserve the
manifest splits and group IDs.
