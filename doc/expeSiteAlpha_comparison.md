# HyperSIGMA on expeSiteAlpha: clusters and probe against `cls_final`

20 December 2026. HyperSIGMA (hscl) run on the expeSiteAlpha drone cube and compared
with the reference land-cover raster `cls_final`, the same comparison the
geovision `hyper_features` / `hyper_probe` tools wrap (TODO.md P12).

## Machine and build

- CPU: 11th Gen Intel Core i7-1165G7 @ 2.80 GHz, 16 GB RAM.
- GPU: Intel Iris Xe (NEO, `igpu` profile), shared memory.
- Power: **ac** (never compare benchmarks taken across power states).
- Load at start: 0.34 (1 min).
- hscl: in-tree build of the P12 working tree (version 0.1.0), linked
  against GRASS 8.6 (`/usr/local/grass86`).
- Geovision adapter: `~/dev/MCP_geovision` (`src/geovision/hypersigma.py`),
  tools `hyper_features`, `hyper_probe`, `hyper_denoise`; its end-to-end
  runs on this cube (features, clusters, probe, denoise, background job)
  all passed on 20 Dec 2026.

## Data

- Cube: `expeSiteAlpha_drone/PERMANENT/mosaic_final`, 8471 x 7284 x 408 bands at
  0.03 m (HYSPEX, 411.4-2449.7 nm, reflectance x 10000).
- Window: `[5231, 3247, 1280, 896]` px, centred in the `cls_final` labelled
  block (`[4002, 7740) x [2350, 5041)` in full-map pixels); 280 tiles of
  64 x 64. The labelled block is 3738 x 2691 px, which the dense-map
  accumulator cannot hold on this machine (see "Scale").
- Bands: `window:400-1390` -> the 100-band grid the encoders take
  (P0.5-validated selection).
- Labels: `cls_final` (6 classes), exported and cropped to the window;
  209 nodata pixels inside the window (remapped to unlabeled; they change
  no tile majority). Per-tile majority reference over the 280 tiles:
  class 1: 110, class 2: 21, class 3: 1, class 4: 16, class 5: 129,
  class 6: 3.

## Timings and memory (Iris Xe, NEO, fp32)

| command      | elapsed_s | wall s | peak RSS | tiles/s (end to end) |
|--------------|-----------|--------|----------|----------------------|
| features     | 103.21    | 103.72 | 10.65 GB | 2.71                 |
| cluster k=8  | 67.32     | 67.70  | 10.77 GB | 4.16                 |
| cluster k=5  | 62.58     | 62.90  | 10.79 GB | 4.47                 |
| probe ridge  | 59.85     | 60.11  | 10.79 GB | 4.68                 |

`elapsed_s` is hscl's own (GRASS read + encoders + products); wall time is
`/usr/bin/time` around the process. The end-to-end rate sits below the P10
encoder benchmark (11.0 tiles/s, `performance.md`): the pipeline adds the
GRASS window read, the dense-map assembly and the product writes. Each
command runs the encoders itself (no reuse of a previous features run).

## Probe against `cls_final` (ridge, in-sample)

Agreement **1.0000** on all 280 labelled tiles, and per class:

| class | tiles | correct | agree |
|-------|-------|---------|-------|
| 1     | 110   | 110     | 1.000 |
| 2     | 21    | 21      | 1.000 |
| 3     | 1     | 1       | 1.000 |
| 4     | 16    | 16      | 1.000 |
| 5     | 129   | 129     | 1.000 |
| 6     | 3     | 3       | 1.000 |

Caveats: this is **in-sample** (fit and scored on the same tiles), a ridge
fit in 768 dimensions over 280 samples, and one class has a single tile.
Read it as "the fused features separate the six reference classes
linearly", not as a held-out accuracy. The unsupervised check below needs
no labels and agrees on the structure.

## k-means clusters against `cls_final` (unsupervised)

Spherical k-means on the L2-normalised fused per-tile features; a tile
counts as "correct" when its reference class is the dominant class of its
cluster (ties to the lowest class id):

- **k=8** (sizes 6, 91, 18, 41, 4, 89, 12, 19; 8 iterations, inertia 8.34):
  agreement **0.8500**. Clusters 0/1/6 are pure class 1 (109 of its 110
  tiles); clusters 2/3/5 are dominated by class 5 and hold 120 of its 129
  tiles. Clusters 4 (4 tiles) and 7 (19 tiles) are dominated by class 2,
  so 9 of its 21 tiles count as correct, and the other 9 class-5 tiles are
  in them. Classes 3, 4 and 6 dominate no cluster. Total 109 + 9 + 120 =
  238 of 280 tiles.
- **k=5** (sizes 17, 92, 61, 103, 7; 6 iterations, inertia 9.95):
  agreement **0.8500**. Clusters 0/1 hold 109 of class 1's 110 tiles;
  **all 129 class-5 tiles** land in the clusters dominated by class 5;
  again the rare classes are absorbed into the class-5 clusters.

What this says about the features:

- The two dominant classes are recovered almost perfectly without any
  labels (99 % of class 1, 100 % of class 5 at k=5 in dominant clusters):
  the 768-d fused feature carries the land-cover signal strongly.
- Class 1 splits across several clusters at both k: its internal spectral
  variation exceeds the between-cluster distances k-means finds here.
- k-means is size-driven: of the rare classes (41 of 280 tiles), only
  class 2 earns two small clusters at k=8 and none at k=5, while the
  linear probe separates all six perfectly. The information is in the features; unsupervised clustering
  at small k does not carve it out. Use `hyper_probe` with labels when the
  classes matter, clusters for exploration.

Full per-cluster confusion matrices: `~/.cache/hscl_expeSiteAlpha/cluster_vs_ref.json`.

## Scale: the dense map is the memory wall

`features`, `cluster` and `probe` all accumulate the dense map
(`width x height x 768` float32, about **3 KB per pixel**) in RAM before
writing it. Peak RSS here was 10.7 GB for the 1.15 Mpx window (dense
3.5 GB + tokens 0.34 GB + the GRASS-read cube and OpenCL buffers). The
whole labelled block (3738 x 2691 = 10.1 Mpx) would need about 31 GB for
the dense map alone: it does not fit a 16 GB machine, and the run was
deliberately kept to one window. On bigger machines, or via several
windows (the geovision `window` parameter), the full extent is reachable;
on this one, ~2 Mpx per window is the practical ceiling. The denoising
graph is cheaper (no dense map): 11.6 s for a 128 x 128 window with
`select:191`.

## Reproduce

```sh
cd ~/dev/hypersigma_opencl
HSCL_ARGS="--grass-map mosaic_final --grass-location expeSiteAlpha_drone
    --grass-gisdbase $HOME/grassdata --bands window:400-1390
    --win 5231 3247 1280 896 --quiet --json"
./build/hscl features $HSCL_ARGS ~/.cache/hscl_expeSiteAlpha/expeSiteAlpha
./build/hscl cluster  $HSCL_ARGS --k 8 ~/.cache/hscl_expeSiteAlpha/expeSiteAlpha
./build/hscl cluster  $HSCL_ARGS --k 5 ~/.cache/hscl_expeSiteAlpha/expeSiteAlpha_k5
./build/hscl probe    $HSCL_ARGS --labels ~/.cache/hscl_expeSiteAlpha/cls_win_unlab.tif \
    --method ridge ~/.cache/hscl_expeSiteAlpha/expeSiteAlpha
```

Products kept in `~/.cache/hscl_expeSiteAlpha/`:
the JSON logs, `expeSiteAlpha.labels.npy`, `expeSiteAlpha_k5.labels.npy`,
`expeSiteAlpha.probe_labels.npy`, the cluster/probe maps, `expeSiteAlpha.index.json`, the
label crops and `cluster_vs_ref.json`; the 3.5 GB `expeSiteAlpha.dense.tif` and the
token `.npy` files were removed after the run.