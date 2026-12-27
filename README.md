# Presage

Predictive, SSD-backed mixture-of-experts inference.

Presage is an experimental inference engine designed to run large mixture-of-experts (MoE) language models on consumer hardware. It aims to predict future expert requirements, minimise weight transfers, and overlap storage access with computation while preserving the original model's weights and routing decisions.

The initial research platform is Qwen4-35B-A3B GSQ-RCO on an RTX 3070 with 8 GB of VRAM. The longer-term goal is to support substantially larger models, including NemoChonk and DeepSeek, without requiring their entire expert pools to reside in RAM or VRAM.

**Status:** Research and development plan. Phase 1 has substantial local evidence and tools, but its gate is **not passed**. No Presage performance target is claimed as achieved. Progress is governed by measured milestone gates, not human-development calendar deadlines.

## Objectives

- Keep the majority of cold expert weights on SSD under explicit memory budgets.
- Preserve original quantised weights, expert identities, router decisions and model semantics.
- Predict expert working sets before they are needed, rather than substitute predicted experts for the original router.
- Develop distinct prefill and decode strategies that share a memory scheduler.
- Support long-context inference, ultimately up to 256K tokens on the reference hardware.
- Validate the approach through simulation, physical I/O replay and real inference before building a complete standalone runtime.
- Implement a Linux-first Rust runtime with C++/CUDA execution kernels and an OpenAI-compatible API.

Presage is not a model-pruning, expert-merging or weight-requantisation project. Its predictors may be trained separately, but the underlying LLM weights remain unchanged. The existing Strata configuration (including its INT8 KV option) defines the primary numerical reference; streaming must introduce no additional numerical or behavioural regression relative to that matched reference. An FP16 KV run is a separate configuration, not an interchangeable accuracy baseline.

## Reference platform

| Component | Reference configuration |
| --- | --- |
| GPU | NVIDIA RTX 3070, 8 GB VRAM (SM86) |
| CPU | Intel Core i7-12700KF |
| RAM | 32 GiB installed |
| Storage | Samsung 980 NVMe SSD |
| OS | Ubuntu 24.04 |
| Initial model | Original Qwen4-35B-A3B GSQ-RCO mixed-quantisation/calibration variant |
| Routed expert pool | 12,108,955,648 bytes (11.28 GiB) per local manifest |
| Trunk architecture | 40 layers, 256 routed experts per layer, top-8 routing |
| Additional model components | Separate PLE (per-layer embedding) table and MTP (multi-token prediction) drafter; validate exact runtime requirements |
| Attention/KV | Existing setup reports 16 query heads and 2 KV heads; verify actual layer types and representation before using capacity formulas |
| Existing files | Native GGUF: 15,051,128,128 bytes; PLE GGUF: 11,520,258,240 bytes; these are file sizes, not live allocations |
| Context target | 256K tokens |

Use the existing original, unpruned GSQ-RCO checkpoint, expert pack, MTP drafter and optimised Strata configuration as references; do not download redundant checkpoint copies. Historical Strata logs for the original GSQ-RCO pack reached a 249,831-token prompt under a 262,144-token INT8-KV context, but 123,690 tokens were prefix-reused and the run logged a KV-streaming overflow. A separate E128 run reached 250,320 tokens, but E128 is a 128-experts-per-layer compressed variant with a separate pack and MTP setup. Neither result contains a long-context retrieval verdict, and neither establishes Presage's strict SSD-resident performance. Exact configurations and caveats are in `EXPERIMENTS.md`.

## Architecture

```mermaid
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
```

The predictor influences where and when weights are loaded, never which experts contribute to a token's output. A missed prediction triggers a verified demand fetch.

## Memory tiers and budget

| Tier | Purpose |
| --- | --- |
| VRAM | Active weights, reusable experts, attention/KV state, activations and GPU workspaces |
| Pinned RAM | Bounded asynchronous staging and near-deadline expert transfers |
| Non-pinned RAM | Bounded warm expert cache that remains physically resident; do not silently count swapped pages as RAM hits |
| NVMe SSD | Complete indexed expert pool; cold weights remain nonresident |

Memory accounting must include staging buffers, duplicate residency, non-expert weights, the PLE table, MTP, KV cache, workspaces and file-backed OS page cache. A RAM page-cache hit is not a physical SSD read. Account for swap activity and use bounded allocation/admission to avoid swapping model state; do not change system-wide swap, swappiness or driver settings.

A strict majority-SSD-resident experiment for the 11.28 GiB expert pool requires less than 5.64 GiB of **unique expert payload** resident in RAM and VRAM combined. Count every physical duplicate against actual memory consumption, even while deduplicating storage identity for unique-payload accounting. Record peak and steady-state residency, transitions and concurrent transfers. An experiment exceeds its budget if model pages or in-flight buffers silently push it over the cap.

### Phase 1 memory evidence and open worksheet

The latest selected no-MTP run used a 262,144-token maximum context, INT8 KV and `--kv-resident 4096`. Strata reported 4,096 of 262,144 cells per QSA layer in VRAM and 2.58 GiB pinned host RAM for full K/V copies. Its log also reports loading the full 11.28 GiB expert arena and successfully registering it with CUDA. This reference run is therefore not a strict SSD-resident experiment: the expert payload alone exceeds the 5.64 GiB majority-SSD limit, before counting the duplicate VRAM cache. Categories below overlap where noted and must not be summed as independent allocations.

| Consumer | VRAM | Pinned RAM | Non-pinned RAM / notes |
| --- | --- | --- | --- |
| Non-expert trunk weights, embeddings and routers | 1,241.47 MiB native dense projections, 398 MiB output head, and 172 MiB pack arena were reported at distinct startup marks; not a single additive total | 970 MiB token-embedding mapping was reported; placement/overlap needs attribution | Part of process PSS/RSS; exact physical and duplicate page residency unresolved |
| Routed expert cache | 2,561 slots, logged as 2.82 GiB; duplicates selected expert payload already present in the host arena | Full 11.28 GiB expert arena was loaded and `cudaHostRegister` succeeded; logical expert payload resident in host RAM is at least 11.28 GiB | This selected baseline fails the strict majority-SSD envelope; source-file cache overlap and arena padding still need attribution |
| KV and recurrent/context state | Session-stage delta after subtracting reported dense projections is about 1,071 MiB, but includes GDN/QSA and other state | 2.58 GiB pinned K/V copies; 4,096/262,144 QSA cells per layer resident in VRAM | No complete non-pinned split reported |
| Activations and GPU scratch | Prompt-path estimate 864 MiB `bytes_needed_owned`; verifier buffers reported as 40.2 MiB; pool/free-memory deltas overlap | Part of the process peak; exact split unavailable | Part of the process peak; exact split unavailable |
| Expert-major token groups and intermediate outputs | Included in prompt/verify workspaces; no independent peak allocation | Not separately identified | Not separately identified |
| PLE table and access cache | PLE is direct-read; device residency was not isolated | No full-table resident allocation established | PLE file is 11,520,258,240 bytes (10.73 GiB); file size is not resident RAM |
| MTP drafter, expert pool and runtime state | Not loaded in selected no-MTP budget; separate 4,096-context MTP run reported 1,919 MiB VRAM | Not measured as a full budget | Not measured as a full budget |
| Transfer staging, predictor and scheduler | Prompt initialization/execution free-memory changes were 10/50 MiB; these are pool deltas, not allocations to add | K/V copies above; full pinned in-flight staging capacity not reported | Application expert host-staging time was 30.7–37.0 ms in representative prompt profiles; buffer capacity not independently accounted |
| OS page cache and other host allocations | — | Not separately attributed | Process peak PSS 17,425 MiB; file-backed PSS reached about 1.45 GiB; system `Cached` peak 18,322 MiB and `MemAvailable` minimum 11,810 MiB; categories overlap |
| OS, drivers, other processes and reserve | Whole GPU used peak 6,690 MiB; Strata process peak 6,324 MiB; 332 MiB whole-device baseline | Included in system headroom measurements | Host has 32 GiB installed; sampled available-memory minimum was 11,810 MiB |
| **Total peak** | **6,324 MiB Strata; 6,690 MiB whole GPU** | **Not fully split by allocation** | **17,425 MiB process PSS peak; host available-memory minimum 11,810 MiB** |

Named CUDA free-memory marks were 7,094 MiB after context/weight-arena setup, 4,782 MiB after dense weights plus session, 4,384 MiB after the output head, 4,216 MiB after other startup work, 1,280 MiB after expert-cache creation, 1,270 MiB after prompt-buffer initialization, 1,220 MiB after the prompt, and 1,176 MiB after verifier binding. These deltas anchor major device allocations, but do not provide an independent label for every internal allocator. See `EXPERIMENTS.md` for measurement notes and non-additive accounting.

**Budget gate remains open:** the selected default arena is known to retain the full 11.28 GiB expert payload in host RAM and is not strict-majority-SSD. A separate 2 GiB resident-budget diagnostic reported 2.00 GiB in its RAM tier and a 2.91 GiB GPU cache, but read-only `mincore` snapshots found 10.79 GiB of the expert source-page union already resident in the host page cache before and after the run. That warm-cache state alone exceeds the 5.64 GiB threshold; it is not evidence of a cold or strict-majority-SSD configuration. Per-tier overlap, duplicate-payload attribution, complete staging and PLE accounting remain open. See `EXPERIMENTS.md` for details.

## Long-context and KV strategy

Retain Strata's existing long-context implementation as the starting point, including its INT8 KV representation where configured. The first task is measurement and reference reproduction, not inventing a new lossy KV scheme.

For illustration, with 40 full-attention layers, two KV heads, a 128-dimensional key/value head, and 262,144 tokens, the raw combined K/V payload is:

```text
KV bytes = 2 × layers × tokens × KV heads × head dimension × bytes per element
FP16: 5.0 GiB
INT8: 2.5 GiB (excluding scale metadata)
INT4: 1.25 GiB (excluding scale metadata; not a proposed default)
```

Verify actual Qwen layer topology, head dimensions, format, metadata, allocation and additional runtime state. This is an illustrative payload calculation, not a measured VRAM footprint.

- **Default:** reproduce the existing matched INT8 KV configuration and validate routing, logits, generated tokens, long-context retrieval and memory use against it.
- **Reference control:** use FP16 KV where feasible; record KV format in all results. INT8 is not mathematically identical to FP16.
- **Lossless placement research:** investigate paging or host offload of exactly the stored KV representation only if necessary; account for transfer cost.
- **Out of scope:** additional lossy KV compression, token eviction, sliding-window changes or hidden context truncation without a separately approved research plan and quality evaluation.

The primary gate is interactive inference with strict SSD-resident expert budgets at a measured short/moderate context. Full 256K-context support is a subsequent gate; report throughput and residency at each context independently. Do not silently offload KV to SSD or sacrifice long-range recall to claim the context fits. If strict residency and 256K cannot both be satisfied, report the conflict and measured alternatives.

## Execution modes and transition

| | Prefill | Decode |
| --- | --- | --- |
| Objective | Maximise reuse across prompt tokens | Minimise per-token transfer stalls |
| Prediction | Expert working sets, utilisation and deadlines | Upcoming expert selections and reuse |
| Scheduling | Expert-major batches, adaptive chunks, dependency-valid layer/chunk order | Multi-layer lookahead, temporal prediction and MTP-aware prefetch |
| Correctness | Original router, experts and attention | Original router, experts and attention |

Prefill is a data-dependent nonlinear computation. Presage does not claim a closed-form shortcut to exact hidden states or KV caches. A lightweight execution planner predicts computational requirements, not replacement model outputs.

### Prefill-to-decode transition

Investigate a predictive cache migration policy during the final part of prompt processing. Prepare the early-decode working set using causally available late-prompt routing history, prompt features and valid MTP signals where available. Retain hot experts when useful, prioritise estimated next use, and evict stale prefill experts only after consumers finish.

Compare against leaving the prefill cache unchanged, conventional LRU/LFU, flushing eligible expert-cache entries, and retaining experts used by the last K prompt tokens. Include a clairvoyant transition policy as a diagnostic. Sweep K and migration start time without using future generated tokens. Measure first-token latency, first 8/32/128 decode-token latency, steady-state TG, SSD reads, wasted prefetches and residency. A migration that speeds early decode but delays prefill more is not automatically an improvement.

## Serving and cancellation

Research single-request execution first. For concurrent requests, compare serial admission with bounded interleaving and sharing verified resident weights; include per-request fairness, memory admission, and aggregate versus per-stream throughput. Cancellation must drop or deprioritise only request-specific speculative work, retain shared requests with live consumers, and release buffers after I/O/CUDA completion. Do not preempt or discard weights still needed by another request.

## Research questions and prior art

1. How much expert traffic can be eliminated through better residency alone?
2. How predictable are future expert selections and working sets at different horizons?
3. Can useful predictions arrive early enough to hide SSD and PCIe latency?
4. Can expert-major prefill amortise transfers over larger feasible token chunks without exhausting memory?
5. Can a joint predictor and deadline-aware scheduler outperform frequency/recency caching and existing router lookahead?
6. How well do solutions transfer to larger MoE architectures under the same hardware limitations?
7. Can early-layer routes or residuals predict different expert identities in later layers? Expert IDs are layer-local: measure learned cross-layer conditional associations, not equality of numeric IDs.
8. Does proactively migrating the cache from the prefill regime to the decode regime improve time to first token and early generation?
9. What memory and compute bottlenecks dominate at long context, and can they be handled without changing the reference KV format?

Predictive expert prefetching, expert caching, router lookahead and layer-major execution are established research directions. Novelty is not assumed.

Audit local Strata and pinned upstream versions before selecting controls. These are comparison candidates, not claims that a current version supports this checkpoint or a matched SSD configuration:

| Candidate | Investigate |
| --- | --- |
| Optimised Strata and router lookahead | Primary model-fidelity reference; available predictors and cache policies under identical candidate and memory budgets |
| llama.cpp MoE offload | Conventional CPU expert placement and applicable storage paths |
| KTransformers | Heterogeneous MoE execution/offload; verify model and hardware applicability |
| Mixtral-offloading (Eliseev and Mazur) | Expert offloading, reuse and prefetch policies |
| vLLM | Expert placement/offload and serving admission in supported configurations |
| SpecPrefetch and related papers | Learned next-layer predictive prefetch and confidence/admission scheduling |
| Other SSD-backed/multi-horizon MoE research | Storage scheduling, expert working-set prediction and memory constraints |

Record repository URLs, commits, papers, capability differences and reproducibility in `RESEARCH.md`. If a competing engine cannot load the same format, do not misrepresent a different checkpoint or memory configuration as a matched comparison. Novelty depends on surpassing appropriate controls, not merely integrating prefetching with SSD storage.

## Feasibility and performance targets

At top-8 out of 256 experts, average uncached routed-weight demand is approximately:

```text
11.28 GiB × 8 / 256 ≈ 0.3525 GiB/token ≈ 378 MB/token
```

This assumes uniform selection by payload size. Use actual routed expert byte counts for real workloads.

### Decode roofline

For a measured steady-state workload and strict residency budget:

```text
B_cold = actual routed expert bytes/token if no expert is cached
B_ssd = required cold expert reads + speculative/redundant reads + other SSD reads
B_ssd ≈ B_cold × (1 − useful byte hit fraction) + waste + other reads
TG ≤ min(effective SSD bandwidth / B_ssd,
         measured compute throughput limit,
         dependency and transfer-latency throughput limit,
         other measured resource throughput limits)
```

If no physical reads are required, the SSD term is not limiting. Include rejected-draft work, physical alignment/read amplification and PLE or other storage traffic in applicable accounting. Byte-hit fraction is not percentage of expert IDs hit, or end-to-end SSD traffic reduction when speculation wastes bandwidth. This roofline is an optimistic necessary bound, not a performance model.

At the measured cold routed payload of 378.405 MB/token, the minimum total SSD
byte reduction relative to that demand is:

| Effective SSD BW | 8 tok/s | 30 tok/s | 50 tok/s | 80 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 0.905 GB/s measured proxy | 70.1% | 92.0% | 95.2% | 97.0% |
| 1.5 GB/s | 50.4% | 86.8% | 92.1% | 95.0% |
| 2.0 GB/s | 33.9% | 82.4% | 89.4% | 93.4% |
| 3.0 GB/s | 0.9% | 73.6% | 84.1% | 90.1% |

With 3 GB/s and no cache, the bandwidth-only ceiling is about 7.9 tok/s; even 8 tok/s needs practical cache headroom. The selected trace subset and native expert manifest give a mean cold routed payload of 378.405 MB/token. The quiet-host random `O_DIRECT` proxy measured 860.45–863.23 MiB/s (0.902–0.905 GB/s) at 1–2 MiB and depth 4, below the 1.5 GB/s recalculation trigger. At 863.23 MiB/s, no-cache routed-payload service is capped at 2.39 tok/s; 8 tok/s requires at least 70.1% total byte reduction before PLE, read amplification, or speculative waste. This is not application effective bandwidth or proof the 8 tok/s target is impossible: strict-budget useful-byte hit rate and exact expert/PLE I/O remain to be measured. See `EXPERIMENTS.md`; do not select targets using advertised sequential bandwidth alone.

### Prefill roofline

Under uniform independent routing, expected distinct experts per layer across `n` tokens is `E × [1 − (1 − k/E)^n]`. With E=256 and k=8, the union quickly approaches the complete layer pool. Real routing is correlated and nonuniform; measure observed unions instead of treating this expectation as a hard bound.

A single fully cold pass through the 11.28 GiB routed pool at 3 GB/s takes approximately 4.0 seconds of SSD service time. This does not imply every prefill reads every expert, especially with resident weights, prefix reuse and partial expert unions. Limited chunk memory may force repeated passes. Compute actual distinct missing bytes per layer/chunk and account for reloads and other I/O.

Prefill can be limited simultaneously by expert streaming, attention/other model computation, PCIe transfer, KV traffic and workspaces. Bound time from the longest dependent chain and resource service requirements, not by summing stages that overlap. Profile actual Qwen attention at multiple prompt lengths; a generic dense-attention FLOP estimate does not prove a particular bottleneck at 256K.

### Performance objectives

| Milestone | Target |
| --- | --- |
| Proof of feasibility | At least 8 tok/s with a strict majority-SSD-resident expert working set at a fixed, reported short/moderate context |
| Research target | 30–50 tok/s under clearly reported memory budgets |
| Stretch goal | 80+ tok/s if demonstrated feasible |
| Long context | Separate 16K, 64K, 128K and ultimately 250K/256K validation |
| Correctness | Original quantised bytes, authoritative expert routing and no additional regression versus matched Strata reference |

Treat all targets as provisional until Phase 1 measurements are frozen. Measured simulator and real-hardware results determine whether they are realistic.

### Predictor latency budget

Initially limit additional prediction/scheduling critical-path overhead to at most 10% of the target token interval. Account for feature extraction, predictor inference, queue decisions, GPU synchronisation and CPU/GPU transfers across all layers, not per invocation. Record total work separately from successfully overlapped work.

| Decode target | Token interval | Additional critical-path budget |
| ---: | ---: | ---: |
| 8 tok/s | 125 ms | 12.50 ms |
| 30 tok/s | 33.33 ms | 3.33 ms |
| 50 tok/s | 20 ms | 2.00 ms |
| 80 tok/s | 12.50 ms | 1.25 ms |
| 100 tok/s | 10 ms | 1.00 ms |

Use low-cost CPU methods or GPU-local features where appropriate. An expensive predictor must demonstrate net wall-clock benefit after its cost; high recall alone is not acceptance.

## Development roadmap

### Phase 1 — Execution traces and hardware profiling

**Status: in progress; gate not passed.** The repository now has a Rust workspace, trace readers/comparators, corpus builder, storage/transfer/compute profiles, a prefill route-override converter, and a validated native-pack MTP verify-route join. Evidence is in `EXPERIMENTS.md`; current caveats are in `TODO.md` and `HANDOVER.md`.

- [x] Locate and inventory the Qwen model, GSQ-RCO pack, separate MTP sidecar and optimised Strata reference build; keep weights and machine-specific paths outside Git.
- [x] Add readers for legacy routing, prefill and direct-generation MTP traces, plus a versioned trace-contract draft.
- [x] Add streaming aligned-prefill comparison and read-only storage profiling.
- [x] Establish quiet-host `O_DIRECT` storage baseline (54 trials) and RAM/CUDA transfer microbenchmarks.
- [x] Build 490 split/group-labelled inputs representing 109,802 prefill positions. Four exact cross-split calibration/validation duplicates were removed; 806 conversation positions use synthetic fixtures only. A development-only 12-input stratified subset is fully traced; the remaining corpus is reserved for later evaluation.
- [x] Capture 1,400 prefill positions across 40 layers (56,000 route rows) and validate expert bounds, finite BF16 weights and row normalisation.
- [x] Repeat CPU-sharing-off prefill captures: all 56,000 route rows, weights and 11,468,800 selected router-input values matched exactly. Convert one trace to 240 FP32 override records and reproduce the 12 generated IDs.
- [x] Validate one same-request native-pack MTP join: 48 output tokens, 24 timed width-two rounds plus initial singleton, and 1,960 route rows. 1,920 input IDs are known; 40 rejected final-window draft IDs are not in the source trace. All verify-path route weights are the fused zero sentinel.
- [x] Measure representative no-MTP compute and prompt-path expert staging, and collect a configured 262,144-context no-MTP memory snapshot.
- [x] Measure direct `O_DIRECT` SSD-read plus pinned H2D overlap separately from the application path; three five-repeat batches showed a 25.9% median wall-time reduction, with Gen1 x16 reported during the second batch.
- [x] Run matched MTP/no-MTP output comparison: the 48 output IDs match. One run reported 53.65 versus 36.76 decode tok/s, but MTP prefill was slower and cache sizes differed slightly; this is a single-workload diagnostic, not a performance claim.
- [ ] Capture router logits, true fused verify weights, rejected MTP proposal IDs and per-event deadlines; do not infer unavailable fields from output tokens or zero sentinels.
- [x] Scope CPU-sharing-off and auto-sharing as separate route configurations. Fixed CPU-sharing-off replay is exact; routes/features differ across modes, so cross-mode route parity is not claimed.
- [ ] Complete per-tier unique expert/file-backed residency and duplicate-page attribution, the staging/page-cache budget, and cold application SSD-to-RAM overlap. A separate 2 GiB resident-budget diagnostic measured 10.79 GiB of already-resident source pages; it is not the selected reference or a cold-cache result. The selected reference itself loads and CUDA-registers the full 11.28 GiB expert arena.
- [x] Run the selected INT8 reference at 16K/64K/128K/250K with planted-fact retrieval checks. Twelve exact-length prompts with unique codes at 10/50/90% passed exact scoring. Historical 250K fills remain capacity-only; the original GSQ run reused a large prefix and overflowed its KV stream.
- [x] Trace and validate the split-safe subset: one lower-median development input from each available domain × length stratum, 4,484 prefill positions across all 40 layers; validation and held-out inputs untouched.
- [x] Scope the five synthetic multi-turn conversation fixtures to chat-template/trace plumbing smoke only. No representative natural-conversation coverage is claimed; no private history is used.
- [x] Record per-layer expert formats and pack/source alignment; audit historical long-context results by exact model/config. Historical fills do not establish retrieval quality; the fresh INT8 ladder above does.

**Gate: not passed.** Remaining gaps include router logits, true fused verify weights, rejected MTP proposal IDs, per-event deadlines, bounded unique expert/file-backed residency and complete staging/page-cache accounting, and cold application SSD staging. Cross-mode route parity is explicitly not claimed because CPU-sharing-off and auto-sharing are separate configurations. The selected INT8 long-context retrieval ladder is complete. Do not claim strict majority-SSD residency, natural-conversation coverage, or complete Phase 1 trace coverage from current evidence.

### Phase 2 — Discrete-event simulator

- [ ] Implement deterministic Rust simulator driven by real routing traces and measured hardware timings.
- [ ] Model dependency-aware compute, SSD queues, PCIe transfers, bounded caches, staging, speculative waste and demand priority.
- [ ] Simulate cold/warm starts; treat RAM and VRAM as distinct resources.
- [ ] Compare on-demand loading, LRU, LFU, available Strata-style lookahead and candidate predictors.
- [ ] Test combined unique resident-expert budgets of 2, 4, 6 and 8 GiB, plus unrestricted residency, when the full memory ledger allows. 6/8 GiB and unrestricted runs are controls, not strict-majority-SSD runs; report peak and steady-state residency.
- [ ] Estimate optimistic analytical bounds and a feasible clairvoyant scheduler with future knowledge.
- [ ] Validate predictions against real I/O replay and representative GPU execution timelines.
- [ ] Report uncertainty and identify bottlenecks at each memory budget.

**Gate:** Establish a feasible clairvoyant schedule at or above 10 tok/s single-stream under strict majority-SSD residency at an agreed initial context before committing to full streaming implementation. If the feasible oracle misses 10, diagnose gaps to the optimistic bound and re-scope; if a valid optimistic upper bound misses 8, do not claim viability. A low feasible oracle alone does not prove impossibility. Use the go/no-go protocol below.

### Phase 3 — Predictive prefill

- [ ] Measure actual expert unions and reuse by prompt length, layer and domain.
- [ ] Establish a layer-major/expert-major baseline with feasible token groups and original gather/combine semantics.
- [ ] Test expert loads per layer/chunk while respecting attention and layer dependencies.
- [ ] Benchmark feasible chunks between 512 and 32,768 tokens and larger where memory permits; track sparse dispatch, activations, KV, workspaces, transfers and dependency stalls.
- [ ] Develop a lightweight prompt-conditioned planner using token embeddings, early routing and hidden-state features.
- [ ] Predict expert utilisation, working sets and deadlines rather than exact model outputs.
- [ ] Investigate exact execution orders that increase reuse without violating causal dependencies.
- [ ] Evaluate prefix caching with matching model, quantisation, positions and all required execution state.
- [ ] Profile attention/dense compute and expert I/O at multiple prompt lengths; measure TTFT and prefill throughput.
- [ ] Develop and simulate predictive prefill-to-decode transition while preserving live expert ownership.
- [ ] Validate against original router; do not substitute predicted weights/routes.

**Gate:** Demonstrate lower weight traffic and/or reduced stalls versus ordinary batching/caching without changing reference results beyond established numerical tolerances.

### Phase 4 — Predictive decode

- [ ] Establish static-frequency, LRU/LFU, exponential-recency and Markov baselines.
- [ ] Reproduce available native router lookahead for a comparable candidate budget.
- [ ] Test cross-layer predictions at multiple lookahead horizons and measure layer-local conditional associations, not equality of layer-local IDs.
- [ ] Train small residual/hidden-state projection predictors; model cross-token reuse and calibrate confidence.
- [ ] Test MTP-conditioned predictions, including rejected-draft costs.
- [ ] Evaluate context-conditioned prediction and dynamic signal selection.
- [ ] Combine predictors only when ablations demonstrate marginal end-to-end value.
- [ ] Measure complete per-token predictor cost, transfers and synchronisation against the 10% budget.
- [ ] Evaluate first-token and early-decode latency after realistic prefill, not only warm steady-state decode.

**Gate:** Improve on non-predictive caching and strongest available lookahead on unseen traces, then confirm meaningful gains in real replay/inference. Report accuracy and on-time useful predictions.

### Phase 5 — Joint residency and scheduling

- [ ] Implement per-expert residency value from reuse probability, next-use estimate, payload size and transfer cost.
- [ ] Add confidence-aware prefetch admission and deadline scheduling; reserve resources for demand misses.
- [ ] Compare size-aware and predicted-next-use eviction with simple policies.
- [ ] Adjust budgets for growing KV, workspaces, PLE and MTP; account for duplicates, file-backed cache and in-flight buffers.
- [ ] Deduplicate requests, cancel/deprioritise stale speculation and rejected drafts, and prevent premature eviction of in-use weights.
- [ ] Test cache migration at prefill/decode boundary against specified controls.
- [ ] Compare serial admission and bounded multi-request sharing/interleaving; track per-stream/aggregate throughput, fairness and cache pressure. Keep this secondary to single-stream gate.
- [ ] Validate feasible 2/4/6/8 GiB expert budgets, including strict majority-SSD residency below 5.64 GiB of unique routed payload; distinguish larger-budget controls.

**Gate:** Measured benefit over each simpler component, bounded memory, correct execution and reliable demand recovery.

### Phase 6 — Independent streaming subsystem

- [ ] Create a Rust workspace and byte-preserving expert-pack importer for variable sizes and existing quantisation formats.
- [ ] Implement aligned indexed store with identity checks, tensor metadata, payload sizes and checksums.
- [ ] Implement asynchronous SSD reads via Linux io_uring and parallel pread fallback; compare buffered/direct I/O and measure physical reads.
- [ ] Implement bounded pinned-memory staging and event-synchronised asynchronous CUDA transfers.
- [ ] Add request deduplication, priority demand reads, backpressure and controlled eviction.
- [ ] Use generation counters, ownership tracking and CUDA events to prevent buffer-reuse races.
- [ ] Reuse same scheduling/predictor logic in simulation and runtime; replay real traces through SSD/RAM/VRAM transfers.
- [ ] Integrate in an isolated Strata research build through a narrow interface; leave production build/service untouched.
- [ ] Verify expert identities, encoded weights, routing, reference logits/tokens and matched prefill/decode performance.

**Gate:** Streaming subsystem beats simpler matched policies in real inference, or document a negative result and measured ceiling. Do not start a standalone engine on simulated gains alone.

### Phase 7 — Standalone runtime

- [ ] Implement independent loading, tokenisation, embeddings, architecture-specific operations and output sampling.
- [ ] Support original Qwen quantisation, shared/dense paths, PLE, attention, router verification, expert kernels, MTP and KV management.
- [ ] Reuse proven appropriately licensed CUDA kernels before optimising custom kernels.
- [ ] Validate layer tensors, routing, final logits and outputs against working reference.
- [ ] Add adaptive prefill/decode scheduling, memory admission, error handling and OpenAI-compatible streaming API.
- [ ] Validate 16K/64K/128K/250K/256K without hidden truncation; add metrics, parser fuzzing and long-run stability checks.

**Gate:** Independent reproducible Qwen inference with full functionality, verified outputs, bounded memory and measured streaming advantages. Work incrementally; do not wholesale-rewrite kernels before Phase 6 proves the mechanism.

### Phase 8 — Larger models

- [ ] Import NemoChonk 95B or another suitable larger MoE checkpoint.
- [ ] Evaluate architecture-specific active payload, dense requirements, cache footprint and feasible SSD budgets.
- [ ] Adapt backends while reusing scheduler, predictor interface and storage system; retrain/evaluate predictors per model as needed.
- [ ] Assess DeepSeek Flash support, model-specific attention, expert routing and additional tables.
- [ ] Publish model-by-model feasibility report before setting performance targets.

**Gate:** Correct execution and measured benefit on larger models. Do not assume Qwen prediction accuracy or throughput transfers unchanged.

## Go/no-go protocol

Record provisional thresholds and hardware-driven revisions in `DECISIONS.md` after profiling but before examining held-out predictor results. Changes after evaluation require an explicit new hypothesis and separate experiment; preserve the original result.

| Decision point | Pre-committed criterion or action |
| --- | --- |
| Phase 1 | Validated traces and full memory ledger. If expert-sized effective SSD bandwidth is below 1.5 GB/s, recompute roofline and stretch targets before prediction research; never assume 3 GB/s. |
| Phase 2 | Feasible oracle ≥10 tok/s under strict residency at frozen initial context. Diagnose gaps if it misses; stop current hardware/model target if defensible optimistic bound is below 8 tok/s. |
| Prefill feasibility | At 16K, flag estimated TTFT above 30 seconds for investigation; UX trigger, not proof 256K is impossible. Evaluate long context separately. |
| Predictor research | Aim for ≥8 tok/s and ≥10% improvement in the selected primary metric over strongest matched simple/lookahead comparator, with predictor overhead in budget. Track oracle gap/uncertainty. |
| Physical replay | Validate transfer counts/timing against actual I/O; aim for ≤15% error in comparable wall-clock scenarios and diagnose mismatches. |
| Real inference | Repeat on held-out prompts with unchanged reference quality, equivalent context/memory/hardware, reproducible net gain and strict residency proof. |
| Long context | Demonstrate existing reference functionality and retrieval at 128K and 250K/256K when feasible; separate capacity and speed claims. |
| Standalone commitment | Proceed only after real streaming gains; otherwise document limits and pivot or stop. |

Stop or re-scope if the hardware upper bound rules out the target, memory accounting cannot establish majority SSD residency, a predictor adds cost without beating ordinary policies, or verified outputs cannot be preserved. Do not redefine success as RAM-only offload, pruning, lossy context reduction or altered routing without an explicitly approved scope change.

## Benchmark and validation protocol

Use existing benchmark records rather than needlessly regenerating them. New matched experiments are necessary for SSD-residency scenarios. Record model/build/config fingerprints; prompt length/domain/context/MTP; effective SSD and PCIe bandwidth; TTFT, prefill/decode rates and early-token latency; physical SSD reads and speculative waste; byte hits by tier, on-time recall and deadline misses; peak memory including page cache/staging; predictor/synchronisation overhead; and expert identities, router agreement, reference logits and generated tokens.

Use repeated matched runs over independent prompts. Separate cold and warm conditions. Compare on-demand loading, ordinary caching, strongest available lookahead, feasible clairvoyant scheduling and no-SSD reference. With same reference kernels require exact expert selection and expected numerical/token agreement under deterministic conditions. For different kernels document tolerances, routing differences and behavioural regression tests; never claim bitwise equality without verification. Prediction mistakes must not change which experts the model executes.

## Proposed repository layout

```text
presage/
├── README.md
├── TODO.md
├── ARCHITECTURE.md
├── RESEARCH.md
├── EXPERIMENTS.md
├── BENCHMARKS.md
├── DECISIONS.md
├── HANDOVER.md
├── crates/       # engine, simulator, predictor, scheduler, cache, storage, formats, server
├── kernels/      # CUDA and CPU
├── models/       # metadata only; do not commit weights
├── tools/        # trace capture, hardware profile, replay and benchmarks
├── experiments/
└── tests/
```

This is a proposed layout, not an inventory of implemented code. Keep model weights, large trace datasets, private machine paths and benchmark secrets outside the repository; reference them through local configuration.

## Technology choices

| Component | Proposed implementation |
| --- | --- |
| Runtime, scheduler, cache, simulator | Rust |
| Storage I/O | Linux io_uring with pread fallback |
| Predictor training | Python |
| Predictor inference | Rust or CUDA, guided by measured cost |
| GPU execution | C++/CUDA, narrow C ABI |
| API | Rust, OpenAI-compatible |
| Initial reference | Existing optimised Strata installation |
| Final runtime | Independent of Strata |

## Agent-assisted execution plan

Use milestone-driven development, not human-oriented weekly deadlines. Continue promptly to the next unblocked task, run independent experiments safely and preserve resumable checkpoints. Do not mark a phase complete before its gate passes. Calendar estimates are aspirational planning aids, not promises; GPU experiments, I/O, numerical debugging, hardware issues and architecture may dominate elapsed time.

## Research discipline

- Maintain a persistent checklist in `TODO.md`; record completion only after its gate passes.
- Record hypotheses/prior art in `RESEARCH.md`, raw results and negative findings in `EXPERIMENTS.md`, matched runs in `BENCHMARKS.md`, decisions in `DECISIONS.md` and resumable instructions in `HANDOVER.md`.
- Separate local reconstruction/predictor metrics from end-to-end correctness and performance.
- Preserve original GSQ-RCO model, research artifacts and production inference configuration.
- Do not delete/move unrelated files, alter BIOS/driver/swap settings, flush global page caches or run destructive storage tests.
- Do not claim novelty, throughput, memory savings or quality preservation without evidence.

## Getting started

The Rust workspace and Phase 1 evidence tools are present. Run `cargo fmt --all --check`, `cargo test --workspace`, and `cargo clippy --workspace --all-targets -- -D warnings` for the local validation suite. Phase 1 has measured storage/transfer baselines, fixed-mode prefill replay, an MTP verify-route join, representative compute and a configured-context memory snapshot; its gate remains open for the gaps above. The discrete-event simulator, streaming runtime and standalone inference engine have not been implemented. First resolve or explicitly accept the Phase 1 trace, residency and corpus-coverage caveats, then freeze hardware-derived go/no-go criteria in `DECISIONS.md`. Produce a bounded-memory feasibility report before investing in an independent runtime.

The central hypothesis is simple: anticipate what the model needs, keep what it will reuse, and load everything else before it becomes critical.
