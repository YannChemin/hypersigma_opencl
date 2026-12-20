# hscl performance (P10)

Measurements of the feature pipeline (both frozen encoders over the tiles
of a cube) on the reference machine, and what they say about where the
time goes. Harness: `tools/bench.c` (public API only) driven by
`tools/bench_sweep.sh`; every line of the raw sweep carries the AC state
and the load average (P10: "on mains power, `upower` logged").

Raw sweep: `doc/bench_sweep_2026-12-20.tsv` (30 runs, all `ac=1`).

## Machine

- CPU: Intel Core i7-1165G7 @ 2.80 GHz (4 cores / 8 threads, Tiger Lake)
- GPU: Intel Iris Xe (TGL GT2), integrated (shared memory)
- OpenCL platforms present: Intel(R) OpenCL Graphics (NEO) with the Iris
  Xe; Portable Computing Language (PoCL) with the CPU; Clover and rusticl
  present but exposing **no device** by default — rusticl needs
  `RUSTICL_ENABLE=iris` to enumerate the Intel GPU here.
- Driver: i915/`xe` kernel driver, NEO from `compute-runtime`.

## Method

`hscl-bench` synthesises a deterministic `W x H x 100` float32 cube
(default 256 x 256 = 16 tiles of 64), prepares it (`scale none`), loads
the two pinned base checkpoints once, then times `hscl_features_run`
(both encoders, full pipeline: tiling, transfer, kernels, dense assembly,
readback) for `--iters` runs after `--warmup` warm runs, and reports the
median and best wall time and tiles/s.

Per-kernel timing: `--kernel-profile` sets `HSCL_PROFILE_KERNELS`, which
creates the queue with `CL_QUEUE_PROFILING_ENABLE`, waits each launch's
event and accumulates the GPU time (START..END) per kernel name; the
report goes out through the context's log callback at destroy. Profiling
serialises the launches (a wait per kernel), so its wall times are not
throughput numbers — only the kernel split is. `--stages` timestamps the
progress callbacks (tiling / encoder loop / dense map) for the host-side
split.

## Results

All runs 256 x 256 = 16 tiles, warmup 1, mains power (`ac=1` on every
line). Tiles/s at the median of 5 runs (3 for rusticl/PoCL):

### Batch size sweep (tiles per launch), NEO / Iris Xe

| batch | fp32 tiles/s | fp16 tiles/s |
|---|---|---|
| 1  | 6.4  | 6.4  |
| 2  | 8.5  | 8.5  |
| 4  | 10.6 | 9.7  |
| 8  | **11.0** | 10.1 |
| 16 | 10.6 | 9.7  |

Batch 1 -> 8 buys ~1.7x (per-launch overhead amortised); 8 -> 16
saturates and slightly regresses (memory pressure on the shared-memory
iGPU). Best configuration overall: **NEO, fp32, batch 8: 11.0 tiles/s**.

### fp32 vs fp16

fp16 does not pay off on this machine: GPU kernel time drops ~9%
(850 ms vs 932 ms per run at batch 8) but wall time is flat-to-worse
(10.1 vs 11.0 tiles/s median). The host-side overhead below dominates,
and the half-precision kernels are not vectorised enough to convert the
smaller tensors into throughput.

### NEO vs rusticl vs PoCL

| platform | best tiles/s (config) | vs NEO |
|---|---|---|
| NEO (Intel Iris Xe)   | 11.0 (fp32, b8)  | 1x    |
| rusticl (Mesa iris)   | 3.4 (fp32, b8)   | 0.31x |
| PoCL (CPU, i7-1165G7) | 1.6 (fp32, b8)   | 0.15x |

rusticl needs `RUSTICL_ENABLE=iris` here. The PoCL number is a floor,
not a ceiling: a concurrent desktop/agent load (loadavg up to ~5 of 8
during the sweep, logged per line) hits the CPU device hardest.

### Per-kernel split (NEO, fp32, batch 8, one timed run, 16 tiles)

| kernel | launches | total | share | avg |
|---|---|---|---|---|
| gemm_big          | 196 | 642.0 ms | 69% | 3.28 ms |
| attention_small   |  48 | 270.9 ms | 29% | 5.64 ms |
| upsample_bilinear |   2 |  10.5 ms |  1% | 5.23 ms |
| layernorm         | 100 |   8.3 ms |  1% | 0.08 ms |
| **GPU total**     | 346 | **931.7 ms** | | |

Wall time of the same configuration: 1451.8 ms. So **~520 ms (36%) is
host-side overhead**: the library `clFinish()`es after every launch, so
host and device never overlap (~1.5 ms per launch x 346 launches).

## Reading

- The 20 tiles/s target is **not met**: best measured is 11.0 tiles/s
  (NEO, fp32, batch 8, both encoders).
- The gap decomposes cleanly:
  1. ~520 ms/run of serialisation overhead (36% of wall). Pipelining the
     enqueues (event wait-lists instead of a `clFinish` per launch) would
     bring wall close to the 932 ms GPU time -> ~17 tiles/s.
  2. The GPU floor itself: 932 ms / 16 tiles = 17.2 tiles/s ceiling in
     fp32 even with zero overhead. Reaching 20 tiles/s (800 ms) needs
     ~15% faster kernels; `gemm_big` alone is 69% of GPU time, and fp16
     already shows a 9% GPU-time reduction when the half-precision
     kernels are made to pay for themselves.
- Both levers are real work (launch pipelining changes the error-check
  semantics of every launch site; the gemm/attention half paths need
  vectorising). Recorded here rather than guessed at: the next phase
  should either take the 11 tiles/s as the P10 baseline and revisit the
  target, or schedule the two optimisations above.

## P10b: chasing the target (20 Dec 2026, session 2)

The two levers above were pursued. Outcome: **the target is not
reachable on this hardware within the precision budget**; the ceiling
is ~12-17 tiles/s. Evidence, in order:

### 1. Launch pipelining (kept)

The three `hscl_vit_*` wrappers (gemm / layernorm / attention) no longer
`clFinish` after every launch: the block stack and the front ends enqueue
as one in-order chain, and the caller synchronises where it consumes
device data (the blocking read/map helpers; every public call ends in a
read). Enqueue-time errors are still caught per launch; runtime failures
surface at the next synchronisation, inside the same public call. The
contract is documented at the top of the "Kernel launches" section of
`src/vit.c`. Denoise is unaffected (its own `dn_launch` still finishes,
and the in-order queue preserves ordering across the shared wrappers).
Clean-run effect: best 11.1 -> 12.5 tiles/s (256x256, fp32, b8).
Regression: 12/12 C drivers + 16/16 pytest.

### 2. A 64x64-tile GEMM for the under-filled shapes (tested, rejected)

Hypothesis: the N = 768 GEMMs (patch embed, proj, fc2) spawn only
24-42 work-groups on the 96-compute-unit device, so three-quarters of
the GPU idles; a `gemm_mid` kernel (64 x 64 tiles, 4 x 4 register
blocks, 8.5 KiB local) would quadruple the work-groups. Implemented and
A/B-forced (`HSCL_GEMM=big|mid|auto`, interleaved, 3 rounds x 5 iters):

| variant | best tiles/s (3 rounds) |
|---|---|
| gemm_big everywhere | 10.6 / 9.8 / 9.9 |
| gemm_mid everywhere | 8.3 / 8.7 / 8.8 |
| auto (mid for wg < 96) | 9.1 / 9.1 / 8.8 |

`gemm_mid` is a uniform ~10-15% loss, even on exactly the shapes it was
meant to help: the GEMMs are **weight-bandwidth-bound, not
occupancy-bound** - halving the arithmetic intensity (64 vs 128 FLOP per
operand element) to buy work-groups loses more than the idle units
cost. The kernel, the selection heuristic and the `max_cu` query were
removed again; the negative result is recorded here.

### 3. The ceiling is size-independent

tiles/s at fp32/b8-16, NEO (best of 4): 256x256 (16 tiles) 12.5,
512x512 (64 tiles) 11.4, 1024x1024 (256 tiles) 10.4. Flat-to-declining
with size: the GPU is saturated at ~10-12 tiles/s; larger cubes do not
amortise better. (Run under rising background load - see the noise note
below - so the exact values drift, the flatness does not.)

### 4. Why ~2x kernel throughput is out of reach here

- `gemm_big` sustains ~650-700 GFLOP/s fp32; it is bandwidth-bound (see
  2), and the only levers left are native half2 or int8/dp4a math.
- Precision budget: the encoder goldens require rel-L2 <= 5e-4 against
  the fp32 PyTorch references. Native half2 accumulation over
  K = 768-3072 errs ~3e-2 (60x over); int8/dp4a ~1e-2 (20x over). The
  current fp16 mode (half storage, fp32 accumulation) is already the
  precision-safe optimum, and its measured -9% GPU time is exactly the
  traffic halving - the compute rate cannot rise without breaking the
  goldens.
- `attention_small` (29% of GPU time) is broadcast-load-bound (K/V
  re-read from global per token row); caching K/V in local memory fits
  the spatial shape (N = 64: 48 KiB) but not the spectral one in fp32
  (N = 100: scores 40 KiB + K/V 51 KiB > the 64 KiB limit), and even a
  perfect attention rewrite saves ~90 ms of the ~930 ms GPU floor -
  the GEMM-bound ceiling remains.

### Noise note (why nothing below ~20% is measurable here)

The reference machine runs several concurrent agent sessions plus the
desktop; during P10b the 1-minute loadavg sat at 3-4 of 8 threads and
individual `gemm_big` launches varied 12x within one profiled run
(min 0.83 ms, max 9.8 ms). The same binary measured 1.37 s and 3.28 s
median wall minutes apart. Best-of-many is the only stable statistic,
and even it drifts ~20%. A target with a 2x margin over the measured
ceiling cannot be validated on this machine regardless of the kernels.

### What would reach 20 tiles/s

1. Relax the golden tolerances (product decision) and ship a native
   half2 or int8/dp4a GEMM: ~2x on 69% of the GPU time.
2. Run the benchmark on hardware with ~2x the fp32/bandwidth headroom
   (the code is portable; only the target number is hardware-bound).
3. Accept ~12 tiles/s (pipelined, batch 8) as the P10 baseline on this
   machine and revisit the target when the machine is quiet or the
   precision policy changes.

