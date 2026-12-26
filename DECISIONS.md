# Decisions

## Initial Phase 1 decisions

1. Reuse the local model, MTP, and Strata resources in place. Do not duplicate
   weights or commit machine-specific paths, private traces, or benchmark
   outputs.
2. Treat legacy Strata routing dumps as routing records only. Do not infer token
   position, prefill/decode phase, timing, or MTP acceptance from fields the
   format does not contain.
3. Start with a streaming, read-only parser for legacy traces. Design a richer,
   versioned trace format only after confirming which instrumentation points are
   needed.
4. Do not launch inference or GPU-transfer benchmarks while the reference GPU
   is occupied. Recheck availability before starting them.
5. Keep all measurements provisional until repeated, matched runs and trace
   correctness checks are complete.
6. Keep the selected GSQ config as a no-MTP baseline. Test the separate MTP
   pack only as an isolated sidecar and do not generalize compatibility beyond
   the exact run that was checked.
7. Treat `STRATA_DBG_FEAT` as a prefill capture source only. A validated
   single-request join now combines direct MTP round logs, route dumps, and
   same-run stdout for native-pack verify routing; do not generalize it to the
   service format.
8. Keep the selected GSQ config as the no-MTP baseline. The separate MTP
   sidecar has one 48-token matched diagnostic run with exact output parity and
   a validated verify-route join; this is not a general performance claim.
9. Treat identical generated text as insufficient evidence of route replay.
   Same-mode CPU-sharing-off route/feature captures are bit-identical and the
   prefill override reproduced output, while cross-mode numerical route drift
   remains.
10. Keep corpus contents and token files under ignored local output directories.
    Preserve explicit split labels and task/document/repository groups; use
    synthetic conversation fixtures rather than private interaction history.
11. The measured random `O_DIRECT` proxy is below 1.5 GB/s, so recompute the
    routed-byte roofline before Phase 2. The selected trace/manifest mean is
    378.405 MB/token; 863.23 MiB/s gives a 2.39 tok/s no-hit ceiling and requires
    70.1% total SSD-byte reduction for 8 tok/s. Keep the target provisional:
    strict-budget cache hits and application bandwidth are not measured, so
    this proxy alone does not establish infeasibility.
12. Treat CPU-sharing-off and auto-sharing as separate route configurations.
    Same-mode CPU-sharing-off repeats are bit-identical, but cross-mode ordered
    top-8 agreement is 42.73%. Route replay/evaluation must match the full
    execution configuration; generated-text equality is not route parity.
