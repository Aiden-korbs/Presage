# Experiments

## Initial environment inventory

Date: 2026-12-26. This is a host snapshot, not a performance benchmark.

- CPU: Intel Core i7-12700KF, 20 logical CPUs.
- RAM: 32 GiB installed.
- GPU: NVIDIA RTX 3070, 8 GiB; driver 620.73.04.
- System NVMe: Samsung 980 1 TB; approximately 164 GiB free at inventory time.
- The initial inference attempt ended before inference because another process
  occupied the GPU and Strata could not pin or allocate the 970 MiB native
  embedding. It was not interrupted at that time. After the user explicitly
  authorized it, the active Strata server was stopped; no other workload was
  stopped. All later captures below were made with no Strata process active.

## Static reference inventory

The selected GSQ-RCO reference config uses Strata 0.1.74.2 and a 40-layer,
256-expert, top-8 model. The native expert manifest declares 12,108,955,648
bytes of expert payload (11.28 GiB). The native GGUF is 15,051,128,128 bytes;
the pack's `dense.bin` is 1,868,714,496 bytes. The PLE GGUF is
11,520,258,240 bytes.

The config does not pass `--mtp`, so this reference configuration remains the
no-MTP baseline. Separate local `mtp/rt` files total 2,004,039,680 bytes (dense
plus expert pack). A limited smoke loaded that sidecar with GSQ-RCO and matched
12 greedy output IDs, but it is not counted as representative MTP validation.

The native expert manifest lists 40 layers, 256 experts per layer and 13 unique
gate/up/down quant-format pairs. Per-layer packed offsets and blob sizes are
4 KiB-aligned; source gate/up/down tensor offsets are 64-byte-aligned but none
of the 120 starts is 4 KiB-aligned. A source-page union therefore cannot be
derived by summing tensor spans, and it has not yet been measured.

The selected 262,144-context no-MTP run explicitly logged a buffered load of
11.28 GiB into the expert arena and `cudaHostRegister PORTABLE ok`. This is
runtime evidence that the full logical expert payload was present in the
registered host arena, not an allocation inferred from GGUF size. Its 2.82 GiB
VRAM expert cache is a duplicate of a subset of that payload. The selected
baseline therefore exceeds the strict majority-SSD resident-expert threshold
by itself; it is a Strata reference run, not a Presage SSD-residency result.
System page-cache pages associated with source GGUF reads and exact arena/page
overlap remain unattributed.

## Legacy trace smoke checks

Date: 2026-12-26. These checks validate parsing only; they are not inference or
performance experiments.

- A prior base routing capture parsed as 360 records across 40 layers, top-k 8.
- A prior HumanEval routing capture parsed as 200 records across 40 layers,
  top-k 8.
- All records in both files had all-zero weight fields. This matches the
  reference source's documented fused multi-token sentinel, so these captures
  cannot be treated as true router weights.
- The files do not label token position, prefill/decode phase, or MTP acceptance.
  Their record counts must not be interpreted as a phase-labeled token count.

## Storage profiler diagnostic

The profiler opened the existing native GGUF read-only with Linux `O_DIRECT`
and tested 1 MiB and 2 MiB sequential/random reads at configured concurrency
1, 4, and 16 (three repetitions). Host activity was high and throughput varied
substantially, so these data are not a quiet-host SSD baseline and support no
performance claim. Raw TSV is kept in the ignored local `results/` directory.

## Quiet-host storage baseline

Date: 2026-12-26. The read-only profiler used Linux `O_DIRECT` against the
existing native GGUF: 64 KiB, 1 MiB, and 2 MiB blocks; sequential and random
access; configured worker depths 1, 4, and 16; and three repetitions per cell
(54 trials total). Medians below are across the three repetitions, in MiB/s:

| Block | Depth | Sequential | Random |
| ---: | ---: | ---: | ---: |
| 64 KiB | 1 | 640.31 | 339.02 |
| 64 KiB | 4 | 828.33 | 835.59 |
| 64 KiB | 16 | 845.30 | 843.98 |
| 1 MiB | 1 | 743.85 | 745.04 |
| 1 MiB | 4 | 861.71 | 860.45 |
| 1 MiB | 16 | 861.66 | 861.11 |
| 2 MiB | 1 | 812.38 | 805.34 |
| 2 MiB | 4 | 862.16 | 863.23 |
| 2 MiB | 16 | 863.02 | 862.89 |

This is an initial quiet-host device baseline, not a model-serving speed
prediction. `O_DIRECT` bypasses the normal page cache, but does not prove that
the SSD controller has no internal cache. Configured worker depth is not
necessarily the device's hardware queue depth. Raw trial data is ignored at
`results/storage-profile-quiet.tsv`.

## Measured routed-byte roofline update

The selected 12-input trace subset contains 4,484 prefill positions. The native
expert manifest gives a per-expert payload size for each layer; summing its
40-layer top-8 routes yields 1,696,767,410,176 cold expert-payload bytes, or
378,404,864 bytes per token (378.405 MB decimal). This is an actual routed-byte
mean for the selected trace, before cache hits. It excludes PLE traffic,
read-amplification, speculative waste, and non-expert reads. Because every
selected expert in a layer has that layer's same packed payload size, this
mean is also the no-hit demand estimate for any token in this model.

The quiet-host random `O_DIRECT` medians at the closest measured block sizes
were 860.45 MiB/s (1 MiB, depth 4) and 863.23 MiB/s (2 MiB, depth 4), or
0.902–0.905 decimal GB/s. These are device-only proxies, not application
effective bandwidth for the non-4-KiB-aligned source tensors. At 863.23 MiB/s,
the routed-payload-only ceiling with no useful cache is 2.39 tokens/s.

| Target | Minimum reduction in total SSD bytes versus the cold routed payload |
| ---: | ---: |
| 8 tok/s | 70.1% |
| 30 tok/s | 92.0% |
| 50 tok/s | 95.2% |
| 80 tok/s | 97.0% |

These reductions require useful byte hits and must be evaluated against total
SSD bytes, including read amplification and wasted/speculative traffic. The
8 tok/s proof target remains provisional rather than disproven: routed payload
must be reduced by at least 70.1% even before PLE, read amplification, or
speculative traffic. The required hit rate under a strict residency budget has
not been measured. This satisfies the README's
below-1.5-GB/s roofline-recalculation trigger; actual expert reads, PLE traffic,
and application throughput remain open.

### Trace-order expert-cache simulation (not a residency result)

I also replayed the stratified prefill feature files in their recorded
chunk-major, layer-major, token/top-8 order, charging one native expert payload
per selected ID. An independent LRU cache starts empty for each of the 12
samples. Across 4,484 positions and 1.697 TB of cold routed payload, simulated
SSD payload was 0.172 TB for 0.5–6 GiB LRU capacities (89.9–90.0% reduction),
0.087 TB at 8 GiB (94.9%), and 0.080 TB at 10 GiB (95.3%).

This is only a trace-order sensitivity calculation. It does not model Strata's
profile-ranked RAM arena, GPU expert cache, kernel scheduling, asynchronous
prefetch, page sharing, PLE, source-read alignment, or other SSD traffic; the
feature files are prefill routes, not a decode trace. It is not a measured hit
rate or proof that any `--resident-budget-gib` setting reaches the simulated
capacity. Actual page-union residency and application I/O remain open.
Reproduce the calculation with `scripts/simulate_trace_expert_lru.py`, using
the local selection manifest, trace directory, and native-expert manifest.

## RAM and CUDA transfer microbenchmark

Date: 2026-12-26. A read/write-free CUDA microbenchmark used 32 MiB maximum
temporary buffers on an NVIDIA RTX 3070, five repetitions, and reports MiB/s.
For 32 MiB copies, host `memcpy` measured 26,621.64 MiB/s; pageable/pinned H2D
measured 1,458.78/1,516.20 MiB/s; pageable/pinned D2H measured
1,555.94/1,857.20 MiB/s. Across the tested 64 KiB, 1 MiB, 8 MiB, and 32 MiB
sizes, H2D was approximately 1,459–1,585 MiB/s and pinned D2H
1,472–1,857 MiB/s.

These are repeated buffer copies, not SSD-to-RAM staging and not model compute.
The host `memcpy` figure is buffer-size/cache dependent. Raw output is ignored
at `results/cuda-transfer-profile.tsv`.

## Direct SSD-read and PCIe H2D overlap

Date: 2026-12-26. A new read-only probe used the existing 15,051,128,128-byte
native GGUF on the local ext4 NVMe filesystem. It issued 1 MiB sequential `O_DIRECT`
reads into page-aligned CUDA-pinned buffers, then copied 64 MiB to a 1 MiB GPU
destination. Five repetitions were captured in each of three batches (15 trials
per arm); the pipeline used four pinned read buffers and synchronized a buffer
only before reusing it.

| Arm | Median elapsed for 64 MiB payload | Equivalent payload rate |
| --- | ---: | ---: |
| Direct read only | 86.049 ms | 743.76 MiB/s |
| Pinned H2D only | 41.155 ms | 1,555.10 MiB/s |
| Serialized direct read then H2D | 125.865 ms | 508.48 MiB/s |
| Four-buffer pipelined direct read + H2D | 93.302 ms | 685.94 MiB/s |

The pipelined arm reduced the serialized arm's median wall time by 25.87%.
For serialized and pipelined arms, “equivalent payload rate” is 64 MiB divided
by elapsed time; each arm performs 64 MiB of reads and 64 MiB of H2D copies.
`nvidia-smi dmon` sampled up to 772 MB/s Rx and 83 MB/s Tx during the first
batch. In a second batch, all 28 live PCIe polls reported Gen1 x16 while copies
were queued; the GPU-utilization field remained at its coarse 0% resolution.

This demonstrates that direct storage reads and H2D transfers can overlap on
this device path. It is not a Strata staging-scheduler result or an application
cold-cache measurement. `O_DIRECT` bypasses the host page cache; it does not
prove that the SSD controller had no cached data. No cache flush, file write,
system setting change, or unrelated-process interruption was used. The third
batch's raw output remains in ignored
`results/storage-pcie-overlap-20261226-batch-03.tsv`; earlier outputs were
retained in the session transcript, not as repository files.

## Live prefill and MTP smoke checks

Date: 2026-12-26. A 20-token prefill smoke traversed all 40 layers (800
layer-token rows); two selected layers included router-input features (40
feature rows). The prefill hook's BF16 route weights were finite and summed to
0.9976–1.0020 per row. The accompanying legacy `--dump-routing` file had 520
top-8 records with all-zero weights, the documented fused multi-token
sentinel; it is not a weight reference.

A longer matched run used a 1,401-token input file; Strata reported 1,400
prefill positions in six chunks of 256 (the final chunk had 120 rows). The
prefill hook emitted 240 batches, 56,000 layer-token rows across 40 layers,
and 2,800 router-input feature rows at selected layers 3 and 16. Across the
trace, expert IDs were 0–255, BF16 weights were finite, and per-row sums were
0.9976–1.0024.

Three trace-on runs used the same input and settings. Their generated 12-token
ID sequences matched, but their route traces did not:

| Pair | Ordered top-8 identical | Same expert set | IDs shared across sets | Same IDs in same slots |
| --- | ---: | ---: | ---: | ---: |
| Run 1–2 | 25,324/56,000 (45.22%) | 39,675/56,000 (70.85%) | 426,675/448,000 (95.24%) | 345,313/448,000 (77.08%) |
| Run 1–3 | 25,035/56,000 (44.71%) | 39,548/56,000 (70.62%) | 426,623/448,000 (95.23%) | 344,153/448,000 (76.82%) |
| Run 2–3 | 25,708/56,000 (45.91%) | 40,093/56,000 (71.59%) | 427,083/448,000 (95.33%) | 346,330/448,000 (77.31%) |

Layer 0's route IDs and BF16 weights match exactly across all pairs, while
every layer 1–39 has mismatches. In the selected router-input features, only
256/1,400 layer-3 rows match bit-for-bit in each pair and no layer-16 rows do;
the equal BF16 element fraction falls from about 49–52% at layer 3 to 7.2–7.8%
at layer 16. This is evidence of upstream numerical drift, not proof of
stochastic top-k behavior. The CUDA route kernel has an explicit lower-expert-ID
tie-break, but logits were not captured, so selection for identical logits has
not been directly tested. Strata logs CPU expert sharing enabled in all runs,
with observed share fractions varying from 0.77 to 0.83; CPU/GPU last-bit
differences are a plausible contributor, and the synchronous trace hook may
also perturb scheduling. Bit-identical BF16 route-weight rows ranged from
7.65–8.38% across the three comparisons.
Ordered route-row agreement falls from 97.57–98.36% at layer 1 to
11.86–14.29% at layer 39.

These initial default CPU-sharing runs failed the route-level replay check. The
prefill hook has no token IDs; the 1,400 prefill rows correspond to the input
except for its final token, which the direct CLI handles on the decode path.
Later fixed-mode captures and prefill route-override replay are documented
below.

The separate MTP sidecar log reported 1,916 MiB of VRAM for its draft layer
(including reported expert and dense-weight subtotals of 816 and 580 MiB). A six-round,
width-two direct `STRATA_SPEC_TRACE` smoke accepted six drafts; its mean logged
round time was 43.049 ms. The MTP and no-MTP runs produced identical 12-token
greedy output IDs. This is only a load/output-parity smoke: the direct trace
contains neither token IDs nor explicit positions, and the sample is too short
to establish representative acceptance or performance.

## Fixed CPU-sharing route replay and route override

Date: 2026-12-26. Two matched 1,400-position, 40-layer captures used the same
256-token chunking and `STRATA_PREFILL_CPU_SHARE=0`, with router-input features
captured at layers 0, 1, 3, and 16. The streaming comparator found exact
agreement across all 56,000 layer-token rows: ordered top-8 IDs, expert sets,
same-slot IDs, BF16 route weights, all 5,600 selected feature rows, and all
11,468,800 captured BF16 feature values. Both runs generated the same 12 output
IDs (SHA-256
`627262e2647316effbb388b3ebb52205c3fc7708b3867e0cdb90ee282dbb9c64`).

Comparing CPU-sharing-off captures against the earlier default/automatic
CPU-sharing runs still shows route drift. Two cross-mode comparisons had
41.71--42.73% ordered top-8 equality, 68.72--69.46% identical expert sets,
94.73--94.92% ID overlap across top-k sets, and 75.15--75.79% same-slot ID
matches. Layer 0 remained exact; later router inputs and routes diverged. This
isolates the previously observed instability to execution mode/numerical
variation rather than repeatability within the fixed CPU-sharing-off mode. It
does not prove that CPU sharing is the sole cause; logits were not captured.

The `STRATA_DBG_ROUTE_OVERRIDE` prompt reader was then exercised: one feature
trace was converted to 240 route-override records, with BF16 weights expanded
to FP32. Strata accepted all 240 records, and the replay generated the same
12-token ID sequence as the source capture. This validates the prefill replay
seam; it does not override decode or verify routing.

## Long MTP and decode-route join

Date: 2026-12-26. A separate MTP sidecar run used the same 1,400-position prompt,
CPU expert sharing off, 4,096-token context, top-k 8, and 48 generated tokens.
It recorded 24 timed width-two rounds, with 23 of 24 proposals accepted. The
round trace averaged 35.871 ms and the MTP draft step averaged 1.742 ms per
round. Strata reported 48 decode tokens in 894.7 ms (53.65 tok/s); the result
is a single-workload diagnostic, not a general speed claim.

The matched no-MTP control used a 1,204-slot expert cache (the MTP run had 1,198
slots) and otherwise held prompt, context, chunking, and CPU-sharing mode fixed.
It generated the exact same 48 IDs (SHA-256
`f2bdb68f27d942f4d769dd6cb8df4f173b3dc92d1ba886b5708bf5721850d236`); its
decode was 48 tokens in 1,305.8 ms (36.76 tok/s). MTP loaded 1,919 MiB of VRAM
(the log attributes 816 MiB to experts and 580 MiB to dense weights). Its
prefill was slower in this one pair (25.74 s vs 22.39 s), so no end-to-end
performance conclusion is drawn.

The new `presage-execution-join` adapter joined the MTP trace, `--dump-routing`,
and same-run stdout. The routing dump had 1,960 records: one initial singleton
plus 48 timed verify rows, across all 40 layers. All expert IDs were in
0--255. The adapter produced 1,960 position/layer route rows, recovered token
IDs for 1,920 rows, and explicitly left the 40 IDs in the rejected final draft
row unknown. All verify-path weights were the zero-filled fused sentinel, not
true router weights. This validates one native-pack, direct-CLI, single-request
join; it does not normalize the service trace format or recover rejected draft
IDs/logits.

## Trace-on/off timing observation

A 1,401-token input was run three times with prefill tracing off and three times
with tracing on (layers 3 and 16 included router-input features). All six
generated 12-token sequences matched. The trace files were 13,264,640 bytes
each. The prefill latencies reported on stdout were:

| Trace | Repeats (ms) | Median (ms) |
| --- | --- | ---: |
| Off | 6,989.1; 7,059.6; 6,722.9 | 6,989.1 |
| On | 6,799.3; 6,889.0; 6,474.9 | 6,799.3 |

The observed trace-on median was 2.7% lower, so these timings do not establish
a positive instrumentation penalty. They are a diagnostic only: route IDs were
not stable across repeated trace-on runs, and the per-layer route path still
needs a validated replay comparison.

A second ABBA-style comparison fixed CPU sharing off and used identical
256-token chunking, prompt, context, and all other environment settings.
The Strata log's trace-off prefill medians were 19,854.9 ms (two runs); trace-on medians were
21,553.0 ms (two runs), an observed +8.6%. Trace-on included feature copies at
layers 0, 1, 3, and 16 and wrote 24.7 MB per capture. All four runs generated
the same 12 IDs, and the two trace-on route/weight/feature captures were
bit-identical. With only two repetitions per arm and substantial run-to-run
variance, +8.6% is a diagnostic, not a stable instrumentation correction.

## Local corpus build

The builder in `scripts/build_phase1_corpus.py` created 490 token inputs with
109,802 planned/effective prefill positions (input token count minus one);
this is corpus coverage, not a claim that all positions have been traced. Split
counts were 69,125 development,
8,327 validation, and 32,350 held out. Domain counts were 68,574 coding, 581
debugging, 14,007 mathematical reasoning, 621 agentic workflow, 20,777 long
document, 806 conversation, and 4,436 general positions.

The source material uses prompt fields only, excludes scoring keys and
HumanEval solutions/tests, preserves explicit WSP splits, and removes four
exact calibration/validation duplicates. Conversation examples are synthetic
multi-turn Strata test fixtures; no private conversation history is included.
Token files and manifests remain in ignored `traces/phase1/corpus-v1/`.

## Split-safe stratified corpus trace subset

Scope decision: the five synthetic multi-turn conversation fixtures are
plumbing smoke coverage only, not representative natural-conversation evidence.
For routing workload coverage, trace a reproducible development-only subset:
one lower-median input (sorted by token count, then stable sample ID) from each
available domain × length stratum. Length bins are short (≤256 input tokens),
medium (257–768), and long (>768). The selection has 12 strata, 12 inputs, and
4,484 prefill positions (input length minus the final token); validation and
held-out splits remain untouched.

Each selected input is run independently with the original GSQ-RCO pack, INT8
KV, the selected control vector, no MTP sidecar, a 4,096-token context, fixed
256-token prefill chunks, and CPU expert sharing disabled; one output token is
generated per input. Capture all 40 layers' prefill route IDs and BF16 weights,
with router-input features at layers 0, 1, 3, and 16. This sample is intended
for short-prompt route/feature and instrumentation coverage, not a
representative natural workload distribution or a long-context retrieval
verdict. The local selection manifest, trace files, and run logs are ignored
under `traces/phase1/stratified-v1/`.

Validation completed: all 12 trace files passed the existing Rust prefill
reader, and every run log confirmed all 40 model layers executed. The files
contain 1,040 batches, 179,360 layer-token route rows, and 17,936 router-input
feature rows. Expert IDs are within 0–255; route weights and captured BF16
features are finite, and per-row top-8 weight sums range from 0.997559 to
1.002686. All 4,484 expected prefill positions are present at every layer.
These traces validate schema and short-prompt route coverage only; they do not
provide router logits, verify-path weights, rejected MTP drafts, long-context
retrieval, or natural-conversation representativeness.

## Historical long-context fills and retrieval caveats

The local Strata log for the original GSQ-RCO native pack records a
262,144-context run with INT8 KV, 4,096 resident KV cells, auto prefill, the
`pack-gsq`/IQ3_XXS trunk, and no `--mtp` sidecar argument. It reached prompt
sizes of 3,391, 13,411, 53,531, 130,651, and 249,831 tokens. These were not a
fresh independent context ladder: at 249,831 tokens, 123,690 were prefix-reused
and 126,141 newly read, taking 65,166 ms (1,935.7 tok/s for newly read tokens).
That request logged 92.7 MiB of KV reads from RAM and `OVERFLOW (too few
resident cells)`. The log has no planted-fact retrieval verdict or input
fingerprint, so it is capacity/throughput evidence only.

Other local 250K results are not interchangeable with the selected primary
configuration:

| Artifact/configuration | What it establishes | Limitation |
| --- | --- | --- |
| Original GSQ-RCO `strata.log` | 249,831-token prompt under INT8 KV and 262,144 context | Large prefix reuse; KV overflow; no retrieval verdict |
| E128 compression result | 250,320-token fill under INT8 KV; 7/7 drafts accepted | E128 retains 128 experts/layer in a separate `pack-e128` compressed variant with an MTP sidecar; not the original 256-expert `pack-gsq`; no retrieval verdict |
| `long-250000.json` | Regular Qwen4-35B-A3B `pack-trunk40`, UD-Q2_K_XL PLE, INT8 KV, prefill argument 2,048; 250,318 tokens | Different checkpoint/pack; MTP startup fell back to no drafter; speed fill only |
| `long-q4-250k.json` | Same regular Qwen4 trunk/PLE, Q4_0 KV, MTP loaded; 250,318 tokens, 6/6 drafts accepted | Different checkpoint and KV configuration; Q4_0 is not the INT8 reference; speed fill only |
| `long-250k-pf4096.json` | Regular Qwen4 trunk/PLE, INT8 KV, prefill argument 4,096; 250,322 tokens | Different checkpoint/pack; MTP startup fell back; matching log association and effective chunk size are ambiguous |
| `exact-auto-deployed-250k.json` | Regular Qwen4 trunk/PLE, auto prefill, INT8 KV; 250,319 tokens read with no request-prefix reuse | Different checkpoint/pack; no retrieval verdict |

The E128 label means 128 retained experts per layer, not a 128K context.
Historical 16K/64K/128K/250K records are speed fills, not a retrieval ladder;
they do not establish retrieval quality. The fresh matched selected-configuration
INT8 ladder below supplies position-controlled planted-fact checks and an
exact-code pass/fail result for each length and depth.

## Fresh INT8 planted-fact retrieval ladder

Date: 2026-12-27. Twelve exact-length prompts were generated with unique planted
codes at 10%, 50%, and 90% of 16,384, 65,536, 131,072, and 250,000 input-token
prompts. Each was launched in a fresh direct-CLI process with the selected
GSQ-RCO no-MTP configuration, INT8 KV, and 262,144 maximum context. Every case
exited successfully, consumed exactly `N-1` prefill tokens, emitted an answer,
and had no KV-overflow marker. Exact-code scoring passed all three 16K, 64K,
128K, and 250K cases.

The first 250K/50% attempt exited 1 during its first prefill chunk with
`prefill copy_i32: unspecified launch failure`; the following 250K/90% attempt
also exited 1 before prefill, reporting that the embedding could not be pinned
and that no GPU devices were found. Afterward `nvidia-smi` could not access the
RTX 3070. Read-only kernel logs show NVIDIA MMU/TLB assertions at approximately
07:14; they do not identify a root cause. A Strata serving process had been
listening on port 8081 since the prior evening, but the original batch's
narrow preflight did not establish that the GPU was otherwise uncontended.

After the failure was recorded, that server was stopped cleanly with user
approval. The GPU remained inaccessible, so the user restarted the machine.
The subsequent boot restored `nvidia-smi` and a valid 2.5 GT/s ×16 idle PCIe
endpoint. The two failed cases were rerun sequentially in a checked
single-process environment. Sunshine remained a small GPU client, but no
Strata server or other retrieval process was active. Both reruns exited 0,
consumed 249,999 prefill tokens, produced exact-code answers, and had no new
kernel allocation, Xid, GPU-loss, TLB, or GSP errors. The successful retries
reported 2,624 expert-cache slots (2.89 GiB VRAM), 7,813-token prompt chunks,
2,169.1 and 2,141.6 prefill tokens/s, and 65.70/63.39 decode tokens/s.

The post-reboot monitor for these 250K retries did not produce its intended
one-second VRAM samples; that sample file contains only its header. It did
preserve empty per-case kernel error deltas, while the run logs and exact prompt
hashes remain the primary evidence. The retries therefore establish retrieval
correctness and absence of observed kernel errors, not VRAM time-series
coverage for those two cases. A separate bounded diagnostic with a corrected
sampler is recorded below. The earlier unrecovered failure remains unexplained;
these results do not prove that VRAM pressure caused it.

## Bounded resident-budget diagnostic

Date: 2026-12-27. This was a separate 2 GiB `--resident-budget-gib` diagnostic,
not the selected default reference: original GSQ-RCO pack, no MTP, INT8 KV,
262,144 maximum context, automatic expert cache, direct PLE reads, and I/O
prefetch disabled. It used a 16,383-token prompt and produced 16 output tokens.
No other Strata workload was active; Sunshine remained a small GPU client. No
global cache flush or system setting change was used.

Strata reported 2.00 GiB of experts in page-locked RAM and 2,646 GPU-cache
slots (2.91 GiB). The prompt ran in two 8,192-token chunks: 7,956.7 ms
(2,059.0 tok/s), 19,348 experts streamed, and 4,651.7 ms of host expert time.
The PLE path took 52.4 ms; 16 output tokens decoded at 28.34 tok/s. The run
exited successfully and produced no new kernel GPU-error markers. These are
diagnostic timings, not a performance comparison with the selected baseline.

A corrected sampler wrote 28 valid CSV samples at roughly 0.5-second intervals
from startup through process exit. Sampled maxima were 6,729 MiB for the whole
GPU, 6,452 MiB for the Strata GPU process, 19,875 MiB RSS and 19,775 MiB PSS;
sampled minimum `MemAvailable` was 20,785 MiB. These categories overlap and
must not be added. `/proc/<pid>/status` reported `VmLck=0`; that field did not
independently account for Strata's CUDA-registered, page-locked 2.00 GiB RAM
copy. The application log is the evidence for that allocation.

The native-expert manifest defines 120 role spans and a deduplicated union of
3,030,088 4 KiB source pages (11.559 GiB). Read-only `mincore` snapshots each
counted 2,827,244 of those pages resident (10.785 GiB, 93.31%), before and after
the run. The snapshot retained only the counts, not a page-by-page identity
comparison. This cache volume was already present before the diagnostic and
was not created solely by it; the run therefore was not a cold-cache
experiment. The resident source-page bytes alone exceed the 5.64 GiB
majority-SSD threshold in page-based accounting, so this observed state is not
a strict majority-SSD result. It also does not by itself resolve overlap with
the RAM copy, GPU cache, other mappings, or the PLE.

At expert-read handoff, Strata's cumulative counters reported 24,783.2 MB of
requested bytes held by the file page cache and 3,669.6 MB not held there
(`mincore` at each read); these are repeated-access byte totals, not unique
resident pages or a direct measurement of SSD bytes. Explicit `pread` I/O
prefetch was off. Process-wide `/proc` `read_bytes` reached 15.15 GB over
startup and the run, but cannot be attributed solely to expert staging. The
raw sampler, logs, and snapshots remain ignored under
`traces/phase1/bounded-residency-v3/`.

## Updated no-MTP memory budget at configured context

Date: 2026-12-26. The follow-up no-MTP run used the selected configuration's
262,144-token maximum context, int8 KV, and `--kv-resident 4096`, plus the same
1,401-token input and 12-token output limit. Strata reported 4,096 of 262,144
cells per QSA layer in VRAM and 2.58 GiB of pinned host RAM for the full K/V
copies. The prompt used one auto-sized 1,536-token chunk. This supersedes the
earlier 4,096-context snapshot for the selected no-MTP configuration.

| Budget term | Observed value | Accounting notes |
| --- | --- | --- |
| Process host memory | Peak RSS 17,431 MiB; peak PSS 17,425 MiB; file-backed PSS reached about 1.45 GiB | Sampled from `/proc/<pid>/smaps_rollup`; category maxima are sampled independently and are not additive. |
| Host headroom | `MemAvailable` minimum 11,810 MiB; system `Cached` peak 18,322 MiB | System-wide samples; cached pages include other files/processes and were not flushed. |
| Whole GPU | 6,690 MiB used maximum; 1,165 MiB free minimum, from a 332 MiB pre-run baseline | Samples every 150 ms. |
| Strata GPU process | 6,324 MiB maximum | `nvidia-smi` per-process samples; the 332 MiB baseline includes the desktop and other non-Strata allocations. |
| Context and initial weight arena | 1,098 MiB used at the first CUDA mark | Includes CUDA context, the 172 MiB pack arena, and allocator/device overhead. |
| Native dense projections | 1,241.47 MiB reported | Loaded before the session mark; contributes to the combined session-stage free-memory delta below. |
| Session: streamed KV, GDN/QSA state, PLE history | Combined dense-plus-session delta 2,312 MiB; approximately 1,071 MiB remaining after subtracting reported native dense projections | Includes GPU-resident KV pages, full-context RoPE/indexer state, GDN state, and other session buffers. The host K/V copies are separately reported as 2.58 GiB pinned RAM. |
| Native output head | 398 MiB free-memory decrement | `STRATA_TRACE` startup mark. |
| Other weights/session/drafter startup allocations | 168 MiB free-memory decrement | No MTP drafter was loaded; grouped startup workspaces remain included. |
| Expert cache | 2,561 slots, logged as 2.82 GiB; 2,936 MiB free-memory decrement | The VRAM slots duplicate a subset of the 11.28 GiB expert arena in registered host RAM; the decrement includes allocator/accounting overhead and is not additive to whole-GPU usage. |
| Prompt path | 864 MiB `bytes_needed_owned`; 10 MiB decrement at init and 50 MiB during prompt | The capacity estimate and free-memory deltas are different views of shared/pool-backed buffers, not additive allocations. |
| Verify buffers and binding | 40.2 MiB reported; 44 MiB free-memory decrement | One named portion of verifier/workspace state; included in device total. |
| PLE file | 11,520,258,240 bytes (10.73 GiB); direct-read table | File size is not resident RAM. Only request rows and buffers are touched; no cache flush was used. |
| Expert arena and token embedding | Full 11.28 GiB expert payload loaded and `cudaHostRegister` succeeded; 970 MiB token-embedding mapping | The arena is a live host copy; source GGUF cache pages and token-embedding mapping may overlap process/system memory views and were not page-unioned. |
| Pack weights | 172 MiB | Weight arena allocation is included in the initial GPU mark; do not add twice. |
| MTP | Not loaded in the selected baseline | Optional MTP sidecar separately reported 1,919 MiB VRAM in the 4,096-context matched run; the server configuration is no-MTP. |

`STRATA_TRACE=1` reported free VRAM of 7,094 MiB after context/weight-arena
setup, 4,782 MiB after dense weights plus session, 4,384 MiB after the native
head, 4,216 MiB after other weights/session setup, 1,280 MiB after expert-cache
creation, 1,270 MiB after prompt-buffer initialization, 1,220 MiB after prompt
execution, and 1,176 MiB after verifier binding. The deltas reconcile to the
final CUDA free sample; grouped items are kept separate from `nvidia-smi` totals
to avoid double counting.

This is a component-accounted budget for the selected no-MTP, 262,144-context,
KV-streamed configuration, not a claim that every internal allocator has an
independent label. The process PSS/RSS and device totals anchor resident peaks;
the named CUDA marks, pinned KV size, weight sizes, prompt capacity, expert
cache, and verifier buffers attribute the major components. Raw samples and
outputs remain ignored in `traces/phase1/` and `results/`.

## Representative compute and application staging

Date: 2026-12-26. Three trace-off no-MTP runs used the same 1,400-position
prompt, 256-token chunks, 4,096 context, and CPU-sharing auto mode. Prefill GPU
timeline/wall times were 6,955, 7,003, and 7,100 ms. The median timing profile
reported 1,441 ms waiting on expert copies (20.6% of the 7,003 ms timeline),
1,624 ms dequantization (23.2%), 1,286 ms gate/up GEMM (18.4%), 1,129 ms down
GEMM (16.1%), and 1,001 ms combine (14.3%). Host expert staging time was
30.7--37.0 ms; the CPU-sharing counter reported 21,918--22,119 routed experts
computed on CPU and 8,086--8,280 DMA-streamed experts per run. Decode measured
12 tokens in 413--429 ms (28.0--29.0 tok/s).

This is an application-level prompt-path staging/compute profile with warm
buffered model access, not a cold SSD-to-RAM result. No global cache flush or
unrelated workload was used. The separate read-only `O_DIRECT` matrix remains
the device-storage baseline; it must not be combined with the application
numbers as if they were the same path.

## Results

These measurements are preliminary. Representative model compute,
single-request route/MTP joins, fixed-mode route replay, a component-accounted
no-MTP memory budget, device-level direct-read/H2D overlap, and a selected
configuration INT8 retrieval ladder are documented. A bounded diagnostic
measured source-page-cache residency, but complete per-tier unique expert
residency, duplicate/file-backed attribution, and cold-cache application SSD
staging remain open. Router logits, rejected MTP proposal IDs, per-event
deadlines, and true fused verify-route weights remain unavailable or
intentionally unmeasured. Keep raw run outputs and machine-local paths outside
version control; do not infer end-to-end performance from storage or transfer
microbenchmarks.
