# Presage

Predictive, SSD-backed mixture-of-experts inference.

Presage is an experimental inference engine designed to run large mixture-of-experts (MoE) language models on consumer hardware. It aims to predict future expert requirements, minimise weight transfers, and overlap storage access with computation while preserving the original model's weights and routing decisions.

The initial research platform is Qwen4-35B-A3B GSQ-RCO on an RTX 3070 with 8 GB of VRAM. The longer-term goal is to support substantially larger models, including NemoChonk and DeepSeek, without requiring their entire expert pools to reside in RAM or VRAM.

Status: Research and development plan. No performance targets in this document are claimed as achieved by Presage.

Objectives

- Keep the majority of cold expert weights on SSD under explicit memory budgets.
- Preserve original quantised weights, expert identities, router decisions and model semantics.
- Predict expert working sets before they are needed, rather than substitute predicted experts for the original router.
- Develop distinct prefill and decode strategies that share a memory scheduler.
- Support long-context inference, ultimately up to 256K tokens on the reference hardware.
- Validate the approach through simulation, physical I/O replay and real inference before building a complete standalone runtime.
- Implement a Linux-first Rust runtime with C++/CUDA execution kernels and an OpenAI-compatible API.

Presage is not a model-pruning, expert-merging or requantisation project. Its predictors may be trained separately, but the underlying LLM remains unchanged.

Reference platform

Component	Reference configuration
GPU	NVIDIA RTX 3070, 8 GB VRAM (SM86)
CPU	Intel Core i7-12700KF
RAM	32 GB DDR4
Storage	Samsung 980 NVMe SSD
OS	Ubuntu 24.04
Initial model	Original Qwen4-35B-A3B GSQ-RCO
Original routed expert pool	11.28 GiB
Trunk architecture	40 layers, 256 routed experts per layer, top-8 routing
Additional model components	Separate PLE table and MTP drafter; validate exact runtime requirements
Context target	256K tokens

The model figures above come from the existing Qwen research setup. Confirm them against the actual local model manifest before running experiments. Use the existing model and optimised Strata configuration as references; do not download redundant checkpoint copies.

Architecture

flowchart TD
    A[Prompt and token history] --> B[Inference orchestrator]
    A --> C[Predictive execution planner]
    B --> D[Authoritative model router]
    B --> E[Attention and model execution]
    C --> F[Deadline-aware scheduler]
    D --> F
    F --> G[VRAM expert cache]
    F --> H[Pinned RAM staging]
    F --> I[Pageable RAM cache]
    F --> J[Indexed NVMe expert store]
    J --> H
    J --> I
    I --> H
    H --> G
    G --> E
    E --> K[Original model outputs]
    E --> C

The predictor influences where and when weights are loaded, never which experts contribute to a token's output. A missed prediction triggers a verified demand fetch.

Memory tiers

Tier	Purpose
VRAM	Active weights, valuable reusable experts, attention/KV state, activations and GPU workspaces
Pinned RAM	Bounded asynchronous staging and near-deadline expert transfers
Pageable RAM	A bounded warm expert cache
NVMe SSD	Complete indexed expert pool; cold weights remain nonresident

Memory accounting must include staging buffers, duplicate residency, non-expert weights, the PLE table, MTP, KV cache, workspaces and file-backed OS page cache. A RAM page-cache hit must not be reported as a physical SSD read.

For the 11.28 GiB Qwen expert pool, a strict majority-SSD-resident experiment requires less than 5.64 GiB of unique expert payload resident in RAM and VRAM combined. Measure this explicitly instead of assuming that a file-backed model is genuinely streamed from SSD.

Two execution modes

	Prefill	Decode
Objective	Maximise reuse across prompt tokens	Minimise per-token transfer stalls
Prediction	Expert working sets, utilisation and deadlines	Upcoming expert selections and reuse
Scheduling	Expert-major batches, adaptive chunks, valid layer/chunk execution order	Multi-layer lookahead, temporal prediction and MTP-aware prefetch
Correctness	Original router, experts and attention	Original router, experts and attention

Prefill is a data-dependent nonlinear computation. Presage does not claim a closed-form shortcut to exact hidden states or KV caches. A lightweight execution planner predicts computational requirements, not replacement model outputs.

Research questions

1. How much expert traffic can be eliminated through better residency alone?
2. How predictable are future expert selections and working sets at different horizons?
3. Can useful predictions arrive early enough to hide SSD and PCIe latency?
4. Can expert-major prefill amortise transfers over larger feasible token chunks without exhausting memory?
5. Can a joint predictor and deadline-aware scheduler outperform frequency/recency caching and existing router lookahead?
6. How well do solutions transfer to larger MoE architectures under the same hardware limitations?

Predictive expert prefetching, expert caching, router lookahead and layer-major execution are established research directions. Novelty is not assumed. Compare against relevant implementations and published methods, including the available Strata lookahead work, before claiming an advance.

Feasibility and performance targets

At top-8 out of 256 experts, the average uncached routed weight demand is approximately:

11.28 GiB × 8 / 256 ≈ 0.3525 GiB/token ≈ 378 MB/token

This is an average based on uniform selection by payload size; use actual routed expert byte counts for real workloads.

At an illustrative sustained SSD bandwidth of 3 GB/s:

Decode target	Maximum SSD reads per token	Minimum read reduction versus uncached
8 tok/s	375 MB	~1%
30 tok/s	100 MB	~74%
50 tok/s	60 MB	~84%
80 tok/s	37.5 MB	~90%

These are optimistic bandwidth-only limits, not throughput predictions. Random read latency, PCIe traffic, computation, rejected speculative transfers and memory constraints can make real performance considerably lower. Measure effective bandwidth at actual expert payload sizes and queue depths.

Large prefill chunks can amortise weight movement across many tokens. A hypothetical single pass through the entire 11.28 GiB expert pool requires about 4.0 seconds of SSD transfer at 3 GB/s; it does not include compute, attention, PLE, KV, PCIe or extra loads caused by chunking.

Milestone	Target
Proof of feasibility	At least 8 tok/s with a strict majority-SSD-resident expert working set
Research target	30–50 tok/s under clearly reported memory budgets
Stretch goal	80+ tok/s if demonstrated feasible
Long context	16K, 64K, 128K and ultimately 250K/256K-context validation
Correctness	Original quantised bytes and authoritative expert routing; reference-validated outputs

Treat all speed objectives as provisional. The measured simulator and real hardware results determine whether they are realistic.

Development roadmap

Phase 1 — Execution traces and hardware profiling (2–4 days)

- [ ] Locate the existing Qwen model, GSQ-RCO pack, MTP drafter and optimised Strata reference build.
- [ ] Reuse the previous activation-capture work where valid; verify that actual prefill, decode and MTP paths are instrumented.
- [ ] Capture per-token/per-layer expert IDs, weights, relevant router logits, causally available hidden-state features and timing.
- [ ] Capture draft, accepted and rejected MTP histories; label feature availability and execution deadlines.
- [ ] Verify trace accuracy, deterministic replay and instrumentation overhead.
- [ ] Record real expert sizes, formats and alignment requirements.
- [ ] Collect an initial 100,000 token positions across coding, debugging, mathematical reasoning, agentic workflows, conversations and long documents.
- [ ] Split by conversation, repository or document before training; prevent future-information leakage.
- [ ] Profile expert-sized random and sequential SSD reads at several queue depths, SSD-to-RAM staging, pinned RAM-to-VRAM transfers and representative compute timings.
- [ ] Audit available disk space and use non-destructive, read-only model-file benchmarks.

Gate: Validated execution traces, measured hardware profile and a complete memory budget. Reuse the existing reference benchmarks where comparable.

Phase 2 — Discrete-event simulator (3–5 days)

- [ ] Implement a deterministic Rust simulator driven by real routing traces and measured hardware timings.
- [ ] Model dependency-aware compute, SSD queues, PCIe transfers, bounded caches, staging, speculative waste and demand priority.
- [ ] Simulate cold and warm starts; treat RAM and VRAM residency as distinct resources.
- [ ] Compare on-demand loading, LRU, LFU, available Strata-style lookahead and candidate predictors.
- [ ] Test combined resident expert budgets of 2, 4, 6 and 8 GiB, plus unrestricted residency. Distinguish these logical budgets from total live allocations.
- [ ] Estimate optimistic analytical bounds and a feasible clairvoyant scheduler with future knowledge.
- [ ] Validate predictions against real I/O replay and representative GPU execution timelines.
- [ ] Report uncertainty and identify the bottleneck at each memory budget.

Gate: Show whether the strict SSD-resident objective is feasible. Do not interpret perfect future knowledge as automatically optimal scheduling. If even an optimistic bound is poor, revisit the design rather than building the full runtime.

Phase 3 — Predictive prefill (1–2 weeks)

- [ ] Measure actual expert unions and reuse as a function of prompt length, layer and domain.
- [ ] Establish a layer-major/expert-major baseline: route a feasible token group, batch selected experts, gather and combine contributions in the original semantics.
- [ ] Test expert loads per layer/chunk; avoid unnecessary reloads while respecting attention and layer dependencies.
- [ ] Benchmark feasible chunk sizes between 512 and 32,768 tokens and larger where memory permits.
- [ ] Develop a lightweight prompt-conditioned planner using token embeddings, early routing and hidden-state features.
- [ ] Predict expert utilisation counts, working sets and deadlines rather than exact model outputs.
- [ ] Investigate exact execution orders that increase reuse without violating causal dependencies.
- [ ] Evaluate prefix caching with matching model, quantisation, positions and all required execution state.
- [ ] Validate runtime behaviour against the original router; do not substitute predicted weights or routes.

Gate: Demonstrate lower weight traffic and/or reduced stalls in measured prefill versus ordinary batching and caching, without changing the reference result beyond established numerical tolerances.

Phase 4 — Predictive decode (1–2 weeks)

- [ ] Establish static frequency, LRU/LFU, exponential recency and Markov routing baselines.
- [ ] Reproduce available native router lookahead for a comparable candidate budget.
- [ ] Test cross-layer predictions at several lookahead horizons.
- [ ] Train small residual/hidden-state projection predictors.
- [ ] Model cross-token expert reuse and confidence calibration.
- [ ] Test MTP-conditioned predictions, including rejected draft costs.
- [ ] Evaluate context-conditioned prediction and dynamic signal selection.
- [ ] Combine predictors only when independent ablations demonstrate marginal end-to-end value.
- [ ] Measure entire per-token predictor cost, including feature extraction, data transfers and synchronisation.

Gate: Improve on non-predictive caching and the strongest available lookahead comparator on unseen traces, then confirm meaningful gains in real replay or inference. Report both prediction accuracy and on-time useful predictions.

Phase 5 — Joint residency and scheduling (3–7 days)

- [ ] Implement per-expert residency value based on reuse probability, next-use estimate, payload bytes and transfer cost.
- [ ] Introduce confidence-aware prefetch admission and deadline scheduling.
- [ ] Reserve resources for demand misses; prevent speculative work from starving required reads.
- [ ] Compare size-aware and predicted-next-use eviction against simple cache policies.
- [ ] Adjust memory budgets for growing KV caches, workspaces, PLE and MTP.
- [ ] Account for duplicate payloads, file-backed cache and in-flight buffers.
- [ ] Deduplicate requests, cancel or deprioritise stale speculation and prevent premature eviction of in-use weights.
- [ ] Validate at 2/4/6/8 GiB expert budgets, including strict majority-SSD-resident runs.

Gate: Measured benefit from the joint policy versus each simpler component, with bounded memory, correct execution and reliable demand recovery.

Phase 6 — Independent streaming subsystem (1–2 weeks)

- [ ] Create a Rust workspace and a byte-preserving expert-pack importer supporting variable sizes and existing quantisation formats.
- [ ] Implement an aligned indexed store with identity checks, tensor metadata, payload sizes and checksum verification.
- [ ] Implement asynchronous SSD reads via Linux io_uring and a parallel pread fallback.
- [ ] Compare buffered and direct I/O where supported; measure physical reads. Direct I/O is not assumed to be GPU zero-copy.
- [ ] Implement bounded pinned-memory staging and event-synchronised asynchronous CUDA transfers.
- [ ] Add request deduplication, priority demand reads, backpressure and controlled cache eviction.
- [ ] Use generation counters, ownership tracking and CUDA events to prevent asynchronous buffer-reuse races.
- [ ] Reuse the same scheduling and predictor logic in simulation and runtime.
- [ ] Replay real traces through physical SSD/RAM/VRAM transfers.
- [ ] Integrate into an isolated Strata research build through a narrow interface; leave the production build and service untouched.
- [ ] Verify correct expert identities, identical encoded weights, routing decisions and reference logits/tokens.
- [ ] Benchmark actual prefill/decode performance at matched context and memory budgets.

Gate: A working SSD streaming subsystem that beats simpler matched policies in real inference, or a documented negative result explaining the measured ceiling. Do not proceed to a standalone engine on simulated gains alone.

Phase 7 — Standalone runtime (3–8+ weeks)

- [ ] Implement independent model loading, tokenisation, embeddings, architecture-specific operations and output sampling.
- [ ] Support original Qwen quantisation, shared/dense paths where applicable, PLE, attention, router verification, expert kernels, MTP and KV management.
- [ ] Reuse proven, appropriately licensed CUDA kernels before optimising custom kernels.
- [ ] Validate layer-level tensors, routing, final logits and generated outputs against the working reference.
- [ ] Add adaptive prefill/decode scheduling, memory admission and error handling.
- [ ] Validate 16K/64K/128K/250K/256K-context workloads without hidden truncation.
- [ ] Add an OpenAI-compatible API and streaming responses.
- [ ] Implement structured metrics, automated regression tests, storage-parser fuzzing and long-run stability checks.

Gate: Independent, reproducible Qwen inference with full model functionality, verified outputs, bounded memory and the measured advantages of the streaming subsystem.

Phase 8 — Larger models (after Qwen validation)

- [ ] Import NemoChonk 95B or another suitable larger MoE checkpoint.
- [ ] Evaluate architecture-specific active payload, dense model requirements, cache footprint and feasible SSD budgets.
- [ ] Adapt execution backends while reusing the scheduler, predictor interface and storage system.
- [ ] Retrain and evaluate predictors per model where necessary.
- [ ] Assess DeepSeek Flash support, including its model-specific attention, expert routing and additional tables.
- [ ] Publish a model-by-model feasibility report before committing to particular performance targets.

Gate: Correct execution and measured benefit on larger models. Do not assume Qwen's prediction accuracy or throughput transfers unchanged.

Benchmark and validation protocol

Use existing benchmark records rather than needlessly regenerating them. New matched experiments are necessary for the new SSD residency scenarios.

For each run, record:

- Model fingerprint, quantisation, build hash and configuration.
- Prompt length, workload domain, context allocation and MTP settings.
- Effective SSD and PCIe bandwidth; note link instability or retraining.
- Time to first token, prefill tok/s, decode tok/s and latency distribution.
- Physical SSD reads and speculative waste per generated token.
- Cache hits by bytes in VRAM and RAM, on-time recall and deadline misses.
- Peak memory across tiers, including OS page cache and staging.
- Predictor compute and synchronisation overhead.
- Expert identity checks, authoritative router agreement, reference logits and generated tokens.

Use repeated, matched runs over independent prompts. Separate cold and warm conditions. Compare against on-demand loading, ordinary caching, the strongest available lookahead and feasible clairvoyant scheduling. Report the no-SSD reference separately.

With the same reference kernels, require exact expert selection and expected numerical/token agreement under deterministic conditions. For different kernel implementations, document numerical tolerances, routing differences and behavioural regression tests; never claim bitwise equality without verification. Prediction mistakes must not change which experts the model executes.

Proposed repository layout

presage/
├── README.md
├── TODO.md
├── ARCHITECTURE.md
├── RESEARCH.md
├── EXPERIMENTS.md
├── BENCHMARKS.md
├── DECISIONS.md
├── HANDOVER.md
├── crates/
│   ├── engine/
│   ├── simulator/
│   ├── predictor/
│   ├── scheduler/
│   ├── cache/
│   ├── storage/
│   ├── model-format/
│   └── server/
├── kernels/
│   ├── cuda/
│   └── cpu/
├── models/
│   └── qwen4/
├── tools/
│   ├── trace-capture/
│   ├── hardware-profile/
│   ├── trace-replay/
│   └── benchmarks/
├── experiments/
└── tests/

This is a proposed layout, not an inventory of implemented code. Keep model weights, large trace datasets, private machine paths and benchmark secrets outside the repository; reference them through local configuration.

Technology choices

Component	Proposed implementation
Runtime, scheduler, cache, simulator	Rust
Storage I/O	Linux io_uring with pread fallback
Predictor training	Python
Predictor inference	Rust or CUDA, guided by measured cost
GPU execution	C++/CUDA, narrow C ABI
API	Rust, OpenAI-compatible
Initial reference	Existing optimised Strata installation
Final runtime	Independent of Strata

Indicative timeline

Milestone	Estimated completion
Traces and hardware profiling	Days 1–4
Simulation and feasibility	Weeks 1–2
Predictive prefill	Weeks 2–4
Predictive decode	Weeks 3–5
Streaming subsystem	Weeks 5–7
Real inference validation	Weeks 6–8
Standalone engine	Weeks 8–16+
Larger model support	Months 4–6+

These are provisional, overlapping research estimates rather than delivery commitments.

Research discipline

- Maintain a persistent, actionable checklist in TODO.md; record completed work only after its gate passes.
- Record hypotheses and prior art in RESEARCH.md, raw results and negative findings in EXPERIMENTS.md, matched runs in BENCHMARKS.md, architectural decisions in DECISIONS.md and resumable instructions in HANDOVER.md.
- Separate local reconstruction or predictor metrics from end-to-end correctness and performance.
- Preserve the original GSQ-RCO model, existing research artifacts and production inference configuration.
- Do not delete or move unrelated files, alter BIOS/driver settings, flush global page caches, or perform destructive storage tests.
- Don't claim novelty, throughput, memory savings or quality preservation without evidence.

Getting started

Implementation has not begun in this repository plan. The first milestone is to initialise the Rust workspace, locate the existing Qwen reference resources, write the persistent task list and develop the trace collector and hardware profiler. Next, produce the bounded-memory feasibility report before investing in the independent inference runtime.

The central hypothesis is simple: anticipate what the model needs, keep what it will reuse, and load everything else before it becomes critical.
