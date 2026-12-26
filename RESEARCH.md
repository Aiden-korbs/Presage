# Research notes

## Phase 1 starting point

The machine has a local Qwen/GSQ-RCO reference setup, an optimized Strata
executable, separate MTP-related artifacts, and prior routing captures. They
remain in their existing locations; this repository does not copy model weights
or trace data.

Static inspection of the available Strata source found that `--dump-routing`
records a layer, top-k count, expert IDs, and weights. In the fused multi-token
path, the source writes zero weights as a unit-weight sentinel. The legacy
format does not encode token positions, execution phase, timings, router logits,
hidden-state features, or MTP draft acceptance/rejection. These are source-level
findings and still need validation against a live run.

The same source has an opt-in `STRATA_DBG_FEAT` prefill hook. It records a
per-layer chunk's starting position, token count, expert IDs and BF16 weights,
with optional router-input hidden features for selected layers. A live
1,400-position prompt capture produced 56,000 layer-token route rows across all
40 layers and 2,800 router-input feature rows at two selected layers. Expert
IDs were in range and route weights finite and normalized to BF16 precision.
The hook does not capture router logits or per-event timing/deadlines.

Strata's existing `collect_profile_traces.py` is useful for expert-use profiles,
but its documented collection is generated-text/decode routing; it does not
capture prompt routing. Existing local captures include task-specific routing
examples, but they are not yet a representative, labeled Phase 1 dataset.

`presage-trace-format` reads that legacy binary format incrementally and
`presage-trace-inspect` summarizes records without loading the entire file. It
also has `presage-prefill-inspect` for the existing prefill debug dump,
including optional BF16 router-input features, and `presage-prefill-compare` to
compare two position-aligned prefill captures without retaining whole files.
These tools adapt legacy, unversioned sources; they are not a substitute for the
contract in `docs/TRACE_SCHEMA.md`.

The prefill hook's position is a per-layer static counter that advances with
each captured chunk. It is suitable for chunk order in a one-request process;
server captures need request boundaries before those positions can be treated
as request-relative. It does not embed token IDs. In the direct CLI path,
Strata sends the final input token through decode rather than prefill, so the
prefill row count is one less than the token-file length. A run manifest must
retain the input-token hash and this boundary when joining routes.

The hook synchronizes CUDA and copies routing data to the host, so its timing
overhead must be measured rather than assumed negligible. Three trace-on runs
with the same input produced differing route rows while the generated token
IDs matched. Pairwise ordered top-8 matches were 45.22%, 44.71%, and 45.91%;
same-expert-set matches were 70.85%, 70.62%, and 71.59%. Layer 0's IDs and BF16
weights matched exactly, but layers 1–39 had mismatches. Captured router inputs
also drift: 256/1,400 layer-3 rows were bit-identical per pair and no layer-16
rows were; equal BF16 feature elements fell from about 49–52% to 7.2–7.8%.
The streaming comparator measured 95.23–95.33% top-k ID overlap when slot order
is ignored, but only 76.82–77.31% identical IDs in the same slots.
Ordered agreement falls from 97.57–98.36% at layer 1 to 11.86–14.29% at layer
39, consistent with accumulated drift.

This points to upstream numerical drift, not established stochastic routing.
The CUDA top-k kernel explicitly breaks equal-value ties by lower expert ID,
but raw router logits were not captured. All three runs had CPU expert sharing
enabled, and their measured CPU-share fractions ranged from 0.77 to 0.83.
Strata documents last-bit output differences from CPU/GPU sharing, so that is a
plausible cause; the synchronizing trace hook may also perturb scheduling. The
smallest next check is two matched captures with CPU sharing disabled and fixed
chunking, adding router-input features at layers 0 and 1. If routes still differ,
capture logits at the first mismatching layer to separate input/projection drift
from top-k selection.

`STRATA_SPEC_TRACE` has different service and direct-generation formats; only
the service format logs draft and committed token IDs. The direct-generation
reader is implemented; a validated native-pack single-request adapter now
supplies positions and available committed token IDs from same-run stdout.
Rejected proposal IDs remain unavailable.

In the direct-generation source, a verifier window starts at the current
generation position `p`; after commit, `p` advances by the committed prefix
(`a + 1`). The current direct trace is emitted after that advance and omits the
first native-pack one-row window. The validated adapter applies this sequencing
rule and checks route-record count/order. A source extension is still required
for rejected proposal IDs, router logits, and true verify-path weights;
per-layer records for general server use still need request/position keys.

The selected GSQ-RCO reference config points to Strata 0.1.74.2 and sets
`--spec 2` without passing `--mtp`. A local reference report also identifies
this setup as “no MTP.” A separate local MTP sidecar loaded with the GSQ target
in a limited smoke run; its six two-token verify rounds accepted six drafts and
the 12 greedy output IDs matched the no-MTP run. This is evidence of basic
load/output parity only, not representative drafter validation. The selected
baseline remains no-MTP.

The local corpus builder produced tokenized inputs representing 109,802 planned
prefill positions from prompt-only WSP/HumanEval material, a long-document
fixture, selected repository test code, and synthetic multi-turn chat-template
fixtures. Only a subset (1,400 positions) has a live full-layer route trace so
far. The builder preserves explicit WSP splits, keeps task/document/repository
groups together, removes exact cross-split duplicates, and does not read answer
keys or solutions. The conversation material is synthetic; no private
transcript corpus is available or included.

## Follow-up Phase 1 evidence (2026-12-26)

Two CPU-sharing-off captures were bit-identical across all 56,000 route rows,
all BF16 weights, and all selected router-input values. A BF16-to-FP32 route
override replay consumed all 240 prompt records and reproduced the same
12-token output. Captures across CPU-sharing modes still differ in later-layer
router inputs and expert routes despite matching output IDs; the data support
numerical-path drift but do not isolate CPU sharing as the sole cause.

A longer MTP-sidecar run produced 48 tokens, with 23 of 24 timed proposals
accepted. A same-run join assigned positions to 1,960 route records (49 token
rows across 40 layers), found expert IDs within model bounds, and recovered
input token IDs for 1,920 rows. The 40 rejected final-window draft IDs are
unknown in the legacy source. Verify weights remain the fused-path zero
sentinel, not true router weights. A matched no-MTP run produced identical
output IDs; this remains a single-workload diagnostic.

Representative no-MTP prompt compute/staging was measured with warm buffered
model access, and a 262,144-token-context memory snapshot attributes the major
CUDA, KV, expert-cache, prompt, and verifier allocations. Cold application
SSD-to-RAM overlap, unique expert residency/duplicate file-backed pages,
router logits, and true verify weights are not measured. The corpus has 490
inputs and 109,802 planned positions, but only one 1,400-position prompt has
live full-layer routing coverage. Synthetic conversation fixtures are the only
conversation examples; their adequacy remains unconfirmed.

## Open questions

- Can source instrumentation expose router logits, true fused verify weights,
  rejected MTP proposal IDs, and per-event deadline fields without changing
  authoritative routing?
- At which stage does cross-mode numerical drift begin, and do route IDs match
  when router logits are bit-identical?
- Which causal features can be captured before each scheduling deadline, and
  what are their transfer and synchronization costs?
- Can unique expert residency, duplicate/file-backed pages, and cold
  application SSD-to-RAM overlap be attributed without flushing global caches?
- Are synthetic multi-turn fixtures adequate for intended conversation
  workload coverage, or can the user provide an approved natural corpus?

No novelty or performance claim is made. Phase 2 must compare with caching and
lookahead baselines available in the reference implementation.
