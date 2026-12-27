# TODO

## Phase 1 — Execution traces and hardware profiling

Status: **in progress; gate open**. Static inventory, legacy trace readers, a
validated native-pack route/MTP join, a validated prefill route-override replay,
a trace-schema draft, a local leakage-aware corpus builder, and storage,
transfer, device-level SSD/H2D overlap, compute, and component memory profiling
are in place. The selected INT8 retrieval ladder also passed at all four context
lengths and three depths. Remaining gaps are listed below; see `EXPERIMENTS.md`
for the evidence and limitations.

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
  Its 0.902–0.905 GB/s random 1–2 MiB proxy is below the 1.5 GB/s trigger; the
  actual routed-byte roofline has been recalculated in `EXPERIMENTS.md`.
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
  conversation history is used. Synthetic conversation fixtures are accepted
  only as plumbing smoke coverage, not as representative natural conversations.
- [x] Collect matched trace-off/on timing pairs and confirm identical generated
  IDs. A fixed CPU-sharing-off ABBA-style comparison found an 8.6% trace-on
  timing increase with two runs per arm; this is diagnostic, not a stable
  correction.
- [x] Profile read-only sequential/random storage and host memcpy plus pinned
  and pageable RAM-to-VRAM/VRAM-to-RAM copies.
- [x] Measure bounded `O_DIRECT` SSD-read/H2D overlap using the existing native
  GGUF; three five-repeat batches showed a 25.9% median wall-time reduction for
  a four-buffer pipeline. This is device-path evidence, not Strata application
  staging.
- [x] Profile representative model compute and application prompt-path expert
  staging under matched conditions. Cold-cache application SSD-to-RAM staging
  and overlap remain unmeasured.
- [x] Capture and attribute the major process, CUDA, KV, expert-cache, prompt,
  and verifier memory terms at the configured 262,144-token no-MTP context.
  That reference run loaded and CUDA-registered the full 11.28 GiB expert arena,
  so it is not strict-majority-SSD.
- [x] Run a separate 2 GiB resident-budget diagnostic with the selected GSQ-RCO
  pack, no MTP, INT8 KV, direct PLE reads, and a 16K prompt. This is a bounded
  configuration smoke, not the reference or a cold-cache measurement. A valid
  sampler and read-only `mincore` snapshots found 10.785 GiB of source pages
  resident before and after the run; this warm page cache alone is above the
  strict-majority-SSD threshold. Details and limitations are in
  `EXPERIMENTS.md`.
- [ ] Complete bounded per-tier residency, duplicate-payload and file-cache
  overlap accounting, plus PLE and pinned/non-pinned staging. Do not add
  overlapping RSS/PSS, mapped weights, page cache, and allocation categories.
- [x] Audit historical long-context logs and distinguish exact GSQ-RCO capacity
  evidence from other Qwen4 configurations. The selected-model log reached
  249,831 prompt tokens under a 262,144 context, but reused a large prefix and
  contains no retrieval verdict.
- [x] Run the selected INT8 reference at the agreed 16K/64K/128K/250K ladder
  with planted-fact retrieval checks. The historical 250K request is not a
  fresh 250K prefill and logged a KV-streaming overflow. Twelve exact-length,
  unique-code prompt files passed exact retrieval scoring at every length and
  depth. The initial 250K/50% and 250K/90% attempts failed before a recall
  verdict during a GPU/driver incident; after a user restart and a clean
  single-process preflight, both cases passed with no new kernel allocation,
  Xid, GPU-loss, TLB, or GSP errors. The original failure remains unexplained;
  the successful retrieval retries do not prove a VRAM-pressure cause. Their
  post-reboot VRAM sampler was header-only; the later valid samples came from a
  separate 16K bounded diagnostic, not these 250K cases.
- [x] Select split-safe corpus trace coverage: one lower-median development
  input from each available domain × length stratum (12 strata, 4,484 prefill
  positions); keep validation/held-out inputs untouched and the remaining
  corpus for later evaluation.
- [x] Capture and validate full-layer route traces for the selected 12-input
  stratified subset: 4,484 positions across all 40 layers, 179,360 route rows,
  and 17,936 selected feature rows. The Rust reader passed all 12 trace files;
  route IDs are bounded, BF16 weights/features are finite, and row sums are
  0.997559–1.002686.

**Gate:** validated execution traces, measured hardware profile, and a complete
memory budget. Not passed: router logits, true fused verify weights, rejected
MTP draft IDs, and per-event deadlines are unavailable; complete bounded
per-tier expert residency, duplicate/page-cache/staging attribution, and cold
application SSD staging are unresolved. CPU-sharing-off and auto-sharing are
separate route configurations; cross-mode parity is not claimed. The selected
INT8 long-context retrieval ladder is complete. Synthetic conversation fixtures
are plumbing-only; no natural-conversation workload coverage is claimed.
