# TODO

## Phase 1 — Execution traces and hardware profiling

Status: **in progress; gate open**. Static inventory, legacy trace readers, a
validated native-pack route/MTP join, a validated prefill route-override replay,
a trace-schema draft, a local leakage-aware corpus builder, and storage,
transfer, compute, and memory profiling are in place. Remaining gaps are listed
below; see `EXPERIMENTS.md` for the evidence and limitations.

- [x] Clone the project and record an initial, non-invasive host inventory.
- [x] Locate candidate Qwen/GSQ-RCO, Strata, and MTP resources; keep their paths
  and model data outside this repository.
- [x] Inspect the reference routing dump format and identify what it does not
  record.
- [x] Add a streaming reader and inspector for existing Strata routing dumps.
- [x] Run parser tests and inspect existing captures read-only.
- [x] Inventory the selected config, build, and expert payload; record that the
  current GSQ reference config has no MTP drafter.
- [x] Draft a versioned trace contract and add readers for existing prefill and
  routing dumps.
- [x] Add a streaming aligned-prefill comparator; reproduce per-run route,
  weight, and selected-feature replay statistics from existing local traces.
- [x] Add a read-only direct-I/O storage profiler for sequential/random reads,
  payload sizes, and configured request concurrency.
- [x] Establish a quiet-host `O_DIRECT` storage baseline: 54 trials over three
  block sizes, two access patterns, three configured depths, and three repeats.
- [x] Capture a live 1,400-position, 40-layer prefill trace and validate expert
  ID bounds, finite BF16 route weights, and per-row normalization.
- [x] Run a limited MTP sidecar load/output-parity smoke; the six-round trace
  accepted six drafts. This is not representative MTP validation.
- [x] Validate a single-request join for native-pack direct MTP verify routing.
  The adapter assigns positions and available committed token IDs from the
  same-run stdout and spec trace; rejected draft IDs and true fused-path verify
  weights are unavailable.
- [x] Validate same-mode prefill route replay with CPU expert sharing disabled,
  and exercise Strata's prefill route-override reader. Cross-mode numerical
  route drift remains; identical generated tokens alone are not route parity.
- [x] Build a split-labeled input corpus with 109,802 planned prefill positions.
  It includes coding, debugging, mathematical reasoning, agentic prompts, long
  documents, and synthetic multi-turn conversation fixtures; no private
  conversation history is used. The full corpus has not yet been traced.
- [x] Collect matched trace-off/on timing pairs and confirm identical generated
  IDs. A fixed CPU-sharing-off ABBA-style comparison found an 8.6% trace-on
  timing increase with two runs per arm; this is diagnostic, not a stable
  correction.
- [x] Profile read-only sequential/random storage and host memcpy plus pinned
  and pageable RAM-to-VRAM/VRAM-to-RAM copies.
- [x] Profile representative model compute and application prompt-path expert
  staging under matched conditions. Cold-cache application SSD-to-RAM staging
  and overlap remain unmeasured.
- [x] Capture and attribute the major process, CUDA, KV, expert-cache, prompt,
  and verifier memory terms at the configured 262,144-token no-MTP context.
- [ ] Resolve unique expert residency, duplicate/file-backed pages, and the
  complete host staging/page-cache budget; do not add overlapping RSS/PSS,
  mapped weights, and allocation categories.
- [ ] Confirm synthetic multi-turn conversation fixtures are adequate for the
  intended workload coverage. No approved natural conversation corpus is
  available; no private history is used.

**Gate:** validated execution traces, measured hardware profile, and a complete
memory budget. Not passed: router logits and true fused verify weights are not
captured, rejected MTP draft IDs are absent, cold application SSD staging and
unique expert residency are unresolved, and conversation-fixture adequacy is
unconfirmed.
