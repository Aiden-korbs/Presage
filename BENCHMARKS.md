# Benchmark plan

Phase 1 has preliminary storage, transfer, and trace-on/off observations. They
are not a complete performance profile: representative compute,
application-specific SSD-to-RAM staging/overlap, route replay, and the full
memory budget remain open. See
`EXPERIMENTS.md` for methods and caveats.

The read-only storage tool is:

```sh
cargo run -p presage-hardware-profile --bin presage-storage-profile -- \
  --file /path/to/existing/model.gguf \
  --block-sizes 65536,1048576,2097152 \
  --depths 1,4,16 --ops 64 --repeats 3
```

It opens the target read-only with Linux `O_DIRECT` and uses aligned buffers.
The depth setting controls concurrent blocking read workers; it does not
guarantee the device's internal queue depth. Run only on an existing
model/expert file and under a quiet host. Save raw output outside Git.

The CUDA transfer and RAM-copy microbenchmark can be built and run with:

```sh
nvcc -O2 -std=c++17 -arch=sm_86 \
  crates/hardware-profile/src/bin/cuda_transfer_profile.cu \
  -o /tmp/presage-cuda-transfer-profile
/tmp/presage-cuda-transfer-profile
```

It uses temporary 32 MiB buffers, performs no file writes, and reports pageable
and pinned H2D/D2H copy bandwidth plus host `memcpy` bandwidth. These are
microbenchmarks, not model-compute timings. Existing Strata logs give
end-to-end prefill times, not isolated compute timings.

## Storage and transfer profile

- Use only existing model/expert files and read-only operations.
- Measure sequential and representative expert-sized random reads at several
  queue depths; distinguish physical reads from RAM/page-cache hits.
- Measure bounded SSD-to-RAM staging and pinned RAM-to-VRAM copies.
- Measure representative expert compute separately from transfers.
- Keep storage-only and GPU-side measurements separate, then run matched
  end-to-end traces to estimate overlap.
- Record device, filesystem, payload sizes/alignment, queue depth, repetitions,
  cache condition, effective bandwidth/latency, and measurement method.
- Do not flush global page caches, overwrite files, or run destructive storage
  tests.

## Trace overhead

- Compare the same reference build, prompt, context, output limit, and MTP
  settings with tracing off and on.
- Repeat matched runs and report prefill/decode latency distributions, output
  identity, routed expert identity, and trace bytes per token position.
- Keep MTP proposals, accepted prefixes, and rejected work separately labeled.
