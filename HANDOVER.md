# Handover

## Current state

Phase 1 is in progress and its gate is open. The repository has a Rust
workspace, readers for legacy routing, prefill, and direct-generation MTP trace
formats, a streaming aligned-prefill comparator, a validated native-pack
execution join, a validated prefill route-override converter, a versioned trace
contract draft, and a local corpus builder. Raw reference assets and captures
remain outside version control.

The selected GSQ config remains a no-MTP baseline (`--spec 2`, no `--mtp`).
Same-mode CPU-sharing-off prefill captures matched exactly across routes,
weights, and selected router-input features; the route-override replay also
reproduced the 12 output IDs. Cross-mode CPU-sharing comparisons still show
route/feature drift despite matching output IDs. A 48-token MTP-sidecar run
validated a single-request verify-routing join: 24 timed rounds plus the
initial singleton, with 40 rejected final-window draft IDs intentionally left
unknown. Fused verify route weights remain an all-zero sentinel, not true
weights.

The workspace has 18 tests; formatting, tests, and Clippy with warnings denied
pass. A quiet-host `O_DIRECT` matrix,
RAM-copy and CUDA-transfer microbenchmarks, representative compute/application
prefill staging, a read-only `O_DIRECT`/pinned-H2D overlap probe, MTP/no-MTP
matched output checks, and configured-context memory profiling are documented
in `EXPERIMENTS.md`. The selected 262,144-context no-MTP baseline loaded and
CUDA-registered the full 11.28 GiB expert arena; its 2.82 GiB VRAM cache is a
duplicate subset, so this baseline is not majority-SSD-resident. The corpus
builder reports 109,802 planned prefill positions with split labels and
exact-duplicate handling. The selected 12-input, development-only stratified
subset now has full-layer captures for all 4,484 prefill positions.

The selected GSQ-RCO Strata log has an INT8/262,144-context run reaching 249,831
prompt tokens, but 123,690 were prefix-reused, the request had no planted-fact
retrieval verdict, and KV streaming logged an overflow. Separate E128 and
regular-Qwen4 250K fills use different model/configuration variants and are not
retrieval evidence.

The storage-triggered roofline recalculation is recorded: routed payload from
the expert manifest and selected traces is 378.405 MB/token; the 0.905 GB/s
random `O_DIRECT` proxy implies a 2.39 tok/s no-cache ceiling and 70.1% total
byte reduction for 8 tok/s. This remains a device-only bound, not an application
result or no-go verdict.

An offline LRU replay in recorded prefill trace order estimates 89.9–90.0%
payload reduction at 0.5–6 GiB and 94.9% at 8 GiB. It is not a residency,
application-I/O, or decode-cache measurement; details and limitations are in
`EXPERIMENTS.md`. Static source inspection also located feasible hooks for
router logits/true verify weights, rejected MTP IDs, and per-event scheduler
deadlines, but no Strata source was changed. The inspected source tree has
invalid worktree metadata, while the alternate checkout already has unrelated
user modifications; identify a clean valid worktree before changing or
rebuilding Strata.

The corpus scope decision is recorded: trace one lower-median, development-only
input from each available domain × length stratum; leave validation and held-out
inputs untouched. A 60-position smoke trace passed the existing prefill reader;
the complete subset then passed the Rust reader and route/weight validation.
It contains 179,360 layer-token route rows and 17,936 selected feature rows.
Synthetic multi-turn fixtures are accepted for plumbing smoke only, not as
evidence of natural-conversation workload coverage.

The gate remains open: router logits, true verify weights, rejected MTP draft
IDs and per-event deadlines are unavailable; cold application SSD-to-RAM
overlap, bounded expert residency and file-backed page attribution are
unresolved. Cross-mode route drift is explicitly scoped to separate
configurations; cross-mode route parity is not claimed. Twelve exact-length
16K/64K/128K/250K INT8 retrieval prompts with unique planted codes are validated;
ten cases passed exact-code scoring (all 16K/64K/128K depths and 250K/10%).
The 250K/50% process ended with a CUDA launch failure; 250K/90% then found no
GPU. A Strata service on port 8081 had been running since the prior evening, so
the batch was not verified as isolated. Post-run `nvidia-smi` cannot access the
GPU, and kernel logs contain NVIDIA MMU/TLB assertions; root cause is unknown.
The server was left untouched. Do not retry, reset the driver, or change system
settings until the service owner confirms the process can be stopped and the
GPU is healthy. The two failed lengths have no retrieval verdict; details are
in `EXPERIMENTS.md`. Do not claim natural-conversation coverage without an
approved corpus.

## Next actions

1. If exact router logits or authoritative verify weights remain phase-gate
   requirements, first identify a clean valid Strata worktree, then add an
   opt-in source hook; do not infer them from the existing fused-path zero
   sentinel.
2. Capture rejected MTP proposal IDs at source if draft-history analysis is
   required; the current join only recovers accepted proposals from committed
   output IDs.
3. Measure a bounded/mapped expert-source configuration's unique page union,
   duplicate mappings, PLE residency, and application-level SSD-to-RAM overlap
   without flushing caches or disturbing unrelated processes.
4. After the server owner confirms it is safe and the GPU is healthy, rerun the
   two failed 250K cases in a verified uncontended environment; use the scoring
   script and do not substitute E128 or other Qwen4 fills.
5. Keep synthetic conversation fixtures scoped to plumbing smoke; obtain an
   approved natural corpus only if that workload coverage becomes a requirement.

Do not add machine-specific paths or raw model/trace artifacts to Git.
