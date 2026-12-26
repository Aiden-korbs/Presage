# Benchmark plan

Phase 1 has storage, transfer, device-level SSD/H2D overlap, representative
compute, route replay, and a component-accounted memory snapshot. The profile is
not complete: application-specific cold SSD-to-RAM staging/overlap, bounded
expert/page residency, long-context retrieval, and trace-field coverage remain
open. See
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

For bounded direct-storage and pinned H2D overlap, build the standalone CUDA
probe:

```sh
nvcc -O2 -std=c++17 -arch=sm_86 \
  crates/hardware-profile/src/bin/storage_pcie_overlap.cu \
  -o /tmp/presage-storage-pcie-overlap
/tmp/presage-storage-pcie-overlap \
  --file /path/to/existing/model-or-expert.gguf
```

It performs 1 MiB Linux `O_DIRECT` reads from an existing file into aligned,
pinned host buffers and enqueues matching H2D copies. Each repeat compares
read-only, H2D-only, serialized read-then-copy, and a four-buffer pipelined
read/copy arm; the file is never modified and no cache flush is used. The
64 MiB window and GPU buffer are fixed and small. This isolates possible
physical-read/H2D overlap, not Strata's model-specific staging scheduler;
`O_DIRECT` bypasses the host page cache but cannot rule out SSD-controller
caching. Check PCIe Rx/Tx with `nvidia-smi dmon` during a run if link telemetry
is needed, and record that telemetry separately from this elapsed-time test.

## Storage and transfer profile

- Use only existing model/expert files and read-only operations.
- Measure sequential and representative expert-sized random reads at several
  queue depths; distinguish physical reads from RAM/page-cache hits.
- Measure bounded SSD-to-RAM staging and pinned RAM-to-VRAM copies.
- Measure representative expert compute separately from transfers.
- Keep storage-only and GPU-side measurements separate. The probe above measures
  device-path read/H2D overlap; matched Strata runs are still needed for
  application-level overlap.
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
