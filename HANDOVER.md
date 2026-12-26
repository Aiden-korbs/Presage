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
prefill staging, MTP/no-MTP matched output checks, and configured-context memory
profiling are documented in `EXPERIMENTS.md`. The corpus builder reports
109,802 planned prefill positions with split labels and exact-duplicate
handling; only a 1,400-position prompt has a live full-layer prefill trace.

The gate remains open: router logits, true verify weights, rejected MTP draft
IDs, cold application SSD-to-RAM overlap, and unique expert/file-backed
residency are unresolved. Synthetic conversation fixture adequacy is also
unconfirmed because no approved natural conversation corpus is available. At
the latest check no Strata process was running; recheck before any new hardware
run.

## Next actions

1. If exact router logits or authoritative verify weights become phase-gate
   requirements, add a Strata source hook; do not infer them from the existing
   fused-path zero sentinel.
2. Capture rejected MTP proposal IDs at source if draft-history analysis is
   required; the current join only recovers accepted proposals from committed
   output IDs.
3. Decide whether the synthetic conversation fixtures are adequate. Do not add
   private conversation history; ask for an approved corpus if natural
   conversation coverage is needed.
4. If a complete residency budget is required, instrument unique expert pages,
   duplicate mappings, and application-level SSD-to-RAM overlap without
   flushing caches or disturbing unrelated processes.
5. The 109,802-position corpus is in ignored `traces/phase1/corpus-v1/`; it has
   split/group labels but has not been fully traced.

Do not add machine-specific paths or raw model/trace artifacts to Git.
