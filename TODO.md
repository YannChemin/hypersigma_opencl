# hypersigma_opencl: TODO

A native C + OpenCL port of HyperSIGMA (the hyperspectral foundation model of
WHU-Sigma), for inference on the user's hyperspectral cubes without PyTorch,
CUDA, OpenMMLab or Python at run time. This is geovision TODO item 12.

The work plan is in Section 5. Each phase ends with its tests passing against
the PyTorch reference dumps of P0. Do not commit or push: the user commits.

Contents:

0. Scope
1. Sources & local files
2. Model specification
3. Budget on the target machine
4. Conventions for this repository
5. Work plan
6. Validation tolerances
7. Open questions & risks
8. Effort, *estimate*

## 0. Scope

HyperSIGMA is two ViTs pretrained with MAE on EO-1 Hyperion patches: a
*spatial* ViT (tokens are 8 x 8 pixel patches) and a *spectral* ViT (tokens
are bands). The authors then fine-tune both, fused, for each task and each
dataset. Only two fine-tuned models are released (HSI denoising). So the port
has three parts, in this order:

- **A. Frozen feature extraction (core, default).** The two base encoders
  exactly as pretrained: global attention in every block, 100-band
  64 x 64 input. Products:
  - per-tile spatial tokens (8 x 8 x 768) and spectral tokens (100 x 768),
    as `.npy` and as dense float rasters (GeoTIFF, or a GRASS raster3d
    with feature dimensions as depths) after an optional on-device PCA to
    k components;
  - host-side heads that need no deep training: k-means clustering, k-NN
    and a ridge / logistic linear probe fitted from a label raster (for
    example geovision's `cls_final`, or user polygons), cosine-distance
    change maps between two dates, similarity search from a query pixel or
    polygon.
- **B. Denoising (released fine-tuned weights).** The full
  `SSFusionFramework` of `ImageDenoising/models/hypersigma/` with the two
  released checkpoints (Gaussian noise, complex noise), on 191-band
  64 x 64 tiles with overlap blending. This needs the deformable
  `SampleAttention`, the adapters and the conv/upsample tail (2.5).
- **C. Generic fine-tuned checkpoints (optional, last).** Load any
  `SSFusionFramework` checkpoint fine-tuned elsewhere (classification,
  segmentation, change detection) through the same graph pieces as B, so a
  model trained on a GPU server can run here.

Out of scope: pretraining and fine-tuning of the transformers (training
kernels, optimisers). Only the small host-side heads of A are fitted here.

Variants: **base** (ViT-B) by default. Large and huge are optional (P13);
huge needs fp16 to fit comfortably (Section 3).

Deliverables:

- **library first**, as yolocl and sam3cl: shared library `libhscl.so.0`
  holding all the work, with a public C header `include/hscl.h`
  (`libhscl-dev`, pkg-config `hscl`), so C programs link it and Python
  calls its functions directly; the command and the Python module are thin
  layers over it (P9);
- command `hscl` (`hscl features`, `hscl cluster`, `hscl probe`,
  `hscl change`, `hscl denoise`, `hscl info`, `hscl selftest`) with JSON
  output on request;
- Python module `hscl` (package `python3-hscl`): ctypes over
  `libhscl.so.0`, numpy arrays in and out, no PyTorch, usable by any
  Python program (geovision is one client);
- Debian packaging: `libhscl0`, `libhscl-dev`, `hscl`, `python3-hscl`;
- weights downloaded on the first run into `$HOME/models/hypersigma/`
  (P1.4).

**Independence from geovision.** `hscl` is a standalone tool with its own
package, installed separately and *before* geovision can use it.
Installing it (package, OpenCL driver, first-run weight fetch) is the
responsibility of the user who installs it. geovision never builds,
installs or downloads anything for `hscl`: it only detects it (`hscl info
--json` on `PATH`, or `import hscl` from `python3-hscl`) and calls it
through the Python module. So
`hscl` must be complete on its own: its own docs, `hscl selftest`, a
stable CLI/JSON and C API (versioned, `hscl --version`), and no import of
or path into geovision.

## 1. Sources & local files

| What | Where | Notes |
|---|---|---|
| HyperSIGMA source | `~/dev/HyperSIGMA` | commit 07e9ea2 (20 May 2026), Apache-2.0 |
| Pretraining models | `Pretrain/models_mae_Spat.py`, `Pretrain/models_mae_Spec.py` | the graph the checkpoints were trained with: **use these for A** |
| Pretraining data loader | `Pretrain/util/datasets.py` (`HyperionDataset`) | input format (2.1) |
| Fine-tuning backbones | `ImageClassification/model/SpatViT_fusion*.py`, `SpecViT_fusion.py`, `ss_fusion_cls.py` | `SampleAttention`, fusion head (C) |
| Denoising model | `ImageDenoising/models/hypersigma/{model,Spatial,Spatial_route,Spectral,Spectral_route}.py` | graph for B |
| Denoising data prep | `ImageDenoising/utility/lmdb_data.py`, `utility/dataset.py` | whole-cube min-max to [0, 1] |
| Weights (HF) | `WHU-Sigma/HyperSIGMA`, revision e0567395f | licence tag apache-2.0 |
| Base weights (local) | `~/models/hypersigma/{spat,spec}-vit-base-ultra-checkpoint-1599.pth` | being fetched by `~/models/fetch_geovision_items.sh` (1.44 + 1.39 GB) |
| Denoising weights | `Denoising_models/hypersigma_{gaussian,complex}_noise_model.pth` on HF | 2.27 GB each, not fetched yet |
| Shape reader | `/tmp/claude-1000/s/333340903807/scratchpad/pthshapes.py` | reads names/shapes from a torch zip without torch; copy into `tools/` (it is in a scratch folder that may be cleared) |
| GEMM / attention kernels to reuse | `~/dev/i.sam3.opencl` (`gemm_big`, layernorm, progress.c), `~/dev/yolo_opencl` (`cmake/embed_kernels.cmake`, `json.c`) | the Iris Xe tuning notes in `~/.claude/CLAUDE.md` apply |
| Test cube | `~/grassdata/expeSiteAlpha_drone`, `mosaic_final@PERMANENT` (8471 x 7284 x 408, 0.03 m) | read with tile-aligned columns (4.3) |

Weights files are torch zip archives (`archive/data.pkl` + one stored,
uncompressed entry per storage). Each checkpoint holds `model`,
`optimizer`, `epoch`, `scaler` and `args`; only `model` is needed, and the
optimizer state is most of the file size.

## 2. Model specification

Everything here was read from the source and, where marked *verified*, from
the checkpoint itself (`pthshapes.py` on the partial download,
18 December 2026). Items marked *to verify* are P0 tasks.

### 2.1 Input (pretraining)

From `HyperionDataset` and the checkpoint `args` (*verified*:
`image_size 64`, `in_channels 100`, `patch_size 8`, `mask_ratio 0.75`,
`norm_pix_loss True`, `data_band '100bands'`, data
`.../100w_64x64Patches`):

- a patch is 64 x 64 pixels of a Hyperion cube (30 m GSD);
- 100 **contiguous** bands, the window start drawn at random per patch,
  so the model has seen every 100-band window of the Hyperion range;
- values = stored value / 4000 (`maxNum=4000`), no per-band mean/std, no
  clipping in this loader. The ImageNet `Normalize` in `transform_train` is
  never applied (the dataset ignores its `transform`).
- Hyperion has about 10 nm band spacing, so 100 bands span about 1 000 nm.

What "stored value" means (L1R radiance DN, scaled radiance, or
reflectance x 10 000) is not stated: see Section 7, risk 1. The port takes
`--scale` and P0.5 measures which scaling the encoder likes best.

### 2.2 Spatial encoder, base (`models_mae_Spat.py`, *verified* shapes)

| Item | Value |
|---|---|
| `patch_embed.proj` | Conv2d 100 -> 768, kernel 8, stride 8, bias: weight `[768,100,8,8]` |
| tokens | 64 x 64 / 8 = 8 x 8 = 64 tokens, row-major (y then x) |
| `pos_embed` | `[1,64,768]`, added after the patch embedding, no cls token |
| blocks | 12, pre-norm: `x += attn(LN1(x)); x += mlp(LN2(x))`, no LayerScale (`init_values=None`, no `gamma_*` keys) |
| LayerNorm | eps 1e-6, affine |
| attention | **global** multi-head in every block during pretraining: `qkv` Linear 768 -> 2304 with bias, 12 heads of 64, scale 64^-0.5, softmax, `proj` 768 -> 768 with bias. The `window`/`window_size` arguments of `Block` are stored but unused in `Attention.forward`. |
| MLP | 768 -> 3072, exact GELU (erf, `nn.GELU`), 3072 -> 768, biases |
| final | `norm` LayerNorm (eps 1e-6) at the end of `forward_encoder` |
| extra keys | `fpn1.0` ConvTranspose2d 768 -> 768 k2 s2 (used by fine-tuning heads only; *verified* P0.2: present as `fpn1.0.weight` `[768,768,2,2]` + bias and the only unexpected keys), `mask_token`, `decoder_*` (MAE decoder, 8 blocks of 512, `decoder_pred` 512 -> 6400 = 8*8*100) |

Feature outputs of the port: last block after `norm` (default), and the raw
outputs of blocks 3, 5, 7 and 11 (the fine-tuning `out_indices`) on request.

Large: 24 blocks, 1024 wide, 16 heads, out indices 7, 11, 15, 23. Huge: 32
blocks, 1280 wide, 16 heads (head dim 80), out indices 10, 15, 20, 31.
*To verify* against those checkpoints if P13 is done.

### 2.3 Spectral encoder, base (`models_mae_Spec.py`)

Forward (`forward_encoder`, masking removed for inference):

1. `x` is `[B, C=100, 64, 64]`; `patch_embed` (patch size 1) flattens it to
   `[B, 4096, C]` (pixel index y*64+x, band last).
2. `spec_embed` = `AdaptiveAvgPool1d(NUM_TOKENS=100)` over the band axis.
   With C = 100 it is the identity. With other C, PyTorch adaptive bins:
   bin i covers `[floor(i*C/N), ceil((i+1)*C/N))`; implement exactly that.
3. Transpose to `[B, 100, 4096]`.
4. `spat_map` Linear 4096 -> 768 (with bias): each spectral token is the
   whole 64 x 64 image of one band, projected. **The spectral encoder is
   therefore tied to 64 x 64 tiles**; the fine-tuning code drops
   `spat_map` for any other size.
5. `+ pos_embed`; then 12 blocks as in 2.2 (global attention), then
   `norm`.

Verified on the downloaded checkpoint (P0.2, `doc/checkpoints.md`):
`spat_map.weight` `[768,4096]` + bias `[768]`; `pos_embed` `[1,100,768]`
(100 rows, no extra token — the fine-tuning loader's `num_extra_tokens = 1`
assumption does not apply to this checkpoint). `SpecMAE.forward_encoder`
never adds `pos_embed` anyway, so the part A spectral encoder runs without
it; the tensor is carried in `.hscl` for B/C but not added. All 253
tensors load strict OK.

The MAE decoder of each checkpoint is kept as an optional part (P1.3
`--keep-decoder`) because it gives a direct test of the input domain (P0.5).

### 2.4 `SampleAttention` (deformable, fine-tuned models only: B and C)

In the fine-tuned backbones, block i uses `SampleAttention` when
`(i + 1) % interval != 0` (interval 3 for base: blocks 0, 1, 3, 4, 6, 7, 9,
10) and global attention otherwise. Its `sampling_offsets` weights do not
exist in the pretraining checkpoints, so **A never uses it**.

For tokens on an `Hp x Wp` grid (spatial: the patch grid; spectral: a
`sqrt(N) x sqrt(N)` grid, 10 x 10 for N = 100), per head h, token n:

- `q, k, v` from `qkv` as usual; `offsets = sampling_offsets(q_all)`
  Linear `768 -> heads * n_points * 2` (n_points 8 in the fusion models),
  reshaped `[B, N, heads, P, 2]`, order (x, y);
- reference point of token n: `((x + 0.5) / Wp, (y + 0.5) / Hp)`;
- location = ref + offset / (Wp, Hp), then `2 * loc - 1`;
- `k_s, v_s` = `grid_sample(k or v as [B*heads, 64, Hp, Wp], loc,
  bilinear, padding zeros, align_corners False)`;
- `a = softmax_p(sum_c q * k_s * scale)`; output `sum_p a * v_s`, then
  `proj`.

One fused kernel per block: offsets GEMM epilogue -> gather -> softmax over
P (8) -> weighted sum. No N x N matrix.

### 2.5 Denoising graph (`ImageDenoising/models/hypersigma/`)

From `model.py` (`spat_vit_b_rvsa`): `img_size 64`, `in_channels 191`
(HYDICE Washington DC Mall, 400-2500 nm), `NUM_TOKENS 100`:

- `spat_encoder`: `SpatialVisionTransformer` (`Spatial.py`), patch size 2,
  `original_channels 191`, with `conv_head` 3x3 (191 -> in_chans),
  `patch_embed_add` (768 -> 180, patch 1), `ConvTranspose2d` 768 -> 768 k2
  s2, bilinear `Upsample` x2 / x4 with `align_corners=True`,
  `conv1_reconstruct` 3x3 768 -> 180, `conv2_reconstruct` 3x3 180 -> 191,
  `conv3_reconstruct`, `conv_tail`; returns `(x0, img_feature)`;
- `spec_encoder`: `Spectral.py`, out index 11, returns tokens plus
  `deform_inputs`;
- `adapter` (`Spatial_route.py`, out index 3, 768 wide) and
  `adapter_spec` (`Spectral_route.py`, 128 wide, out index 3);
- fusion: `spec_weights = sigmoid(fc(relu(fc(avgpool(spec)))))` (100 -> 128
  -> 191, no biases); `ss = (1 + w) * img_feature`; `cat([x0, ss])`
  (382 ch) -> `conv3_reconstruct` 3x3 382 -> 191 -> `conv_tail` 3x3
  191 -> 191.

The adapters and `Spatial.py` forward were **not read line by line** yet.
P0.3 traces the whole graph with the real checkpoint (list every op, shape
and key) and writes `doc/denoise_graph.md` before any C is written.

Input: whole-cube min-max to [0, 1] (`utility/lmdb_data.py`
`minmax_normalize`), 64 x 64 tiles, 191 bands on the HYDICE grid.

### 2.6 Fusion classifier (C only)

`ImageClassification/model/ss_fusion_cls.py`: PCA to 30 components,
33 x 33 patches, spatial patch size 2, `use_abs_pos_emb=True`,
`DR1..4` 1x1 convs 768 -> 128, `fc_spec1..4` (100 -> 128 -> 128, sigmoid),
`(1 + w) * feature`, global average pool, concat 512, MLP 512 -> 256 ->
128 -> classes. `patch_embed` and `spat_map` are re-initialised when
`in_chans != 3` or `img_size != 64`, i.e. always here: these models only
exist after task fine-tuning.

## 3. Budget on the target machine

Laptop i7-1165G7, Iris Xe (NEO 25.27, fp16), 15 GB RAM.

| Item | Size |
|---|---|
| spatial encoder base, fp32 | about 86 M params, 0.35 GB (fp16 0.17 GB) |
| spectral encoder base, fp32 | about 88 M params (with `spat_map` 3.1 M), 0.35 GB |
| MAE decoders (optional) | about 26 M params each |
| denoising model | 2 encoders + adapters, about 0.8 GB fp32 *to verify* (P0.3) |
| huge encoders, fp16 | about 0.63 G params each, 1.3 GB each |
| activations | tiny: 64 or 100 tokens per tile; batch 64 tiles -> 4 096 x 3 072 fp32 MLP hidden = 50 MB |

Compute per 64 x 64 tile (base, 2 x params x tokens): spatial about 11
GFLOP, spectral about 17 GFLOP. With tiles batched so that GEMM M = 4 096+,
the `gemm_big` kernel should run near its 900+ GFLOP/s on mains power, so
about 30 tiles/s for both encoders.

Scale consequence for the expeSiteAlpha cube (0.03 m): at native resolution it is
about 15 000 tiles (8471 x 7284 / 64^2), roughly 10 minutes for both
encoders. But a 64-pixel tile is then 1.9 m wide, against 1.9 km for a
Hyperion tile: the default for drone data is to block-average to a coarser
GSD first (`--gsd`, Section 7 risk 2).

## 4. Conventions for this repository

Apply all of these, as in the user's other OpenCL projects:

- **Language and build:** C11, CMake, `clang-format` (LLVM base, 4
  spaces, Stroustrup braces), snake_case.
- **Licence:** Unlicense `LICENSE`, and in each file a header with
  `MODULE:`/`AUTHOR(S):`/`PURPOSE:`/`SPDX-License-Identifier: Unlicense`
  (no `COPYRIGHT:` line). The README credits HyperSIGMA (Apache-2.0 code
  and weights) and cites the paper.
- **Kernels:** embedded at build time (yolo_opencl's
  `cmake/embed_kernels.cmake`).
- **Device profiles:** `--profile auto|cpu|igpu|dgpu|egpu` (env
  `HSCL_PROFILE`).
  - Detect from `CL_DEVICE_TYPE`, `CL_DEVICE_HOST_UNIFIED_MEMORY`, memory
    sizes, compute units, extensions.
  - Log the chosen profile and the reason.
  - A forced profile that cannot run fails loudly; never fall back
    silently.
- **Precision:** `--precision fp32|fp16` (weights and activations stored
  fp16, arithmetic fp32), validated against fp32 (Section 6).
- **Bandwidth rules:**
  - On an iGPU, map transfers but let the driver place buffers;
    host-allocated buffers only on CPU devices.
  - Fuse bias, GELU and the residual add into GEMM epilogues; fuse
    LayerNorm with the residual where possible.
  - Attention with N = 64 or 100: one work-group per (tile, head) holding
    Q, K, V and the N x N scores in local memory (64 x 64 x 4 B = 16 KB).
  - Weights resident on the device; tiles streamed in double-buffered
    batches on eGPU/remote.
- **CPU profile:** its own kernels (no local memory, vectorised along the
  contiguous axis) or host `cblas_sgemm` on mapped buffers.
- **Profiling:** `HSCL_PROFILE_KERNELS=1` prints per-kernel time, bytes
  and FLOPs, i.e. GB/s and GFLOP/s. Time with `clFinish` and wall clock.
  Record the `upower` state next to every timing; benchmark on mains power
  only.
- **Progress:** MetaMonitor slots `hscl-<command>-<pid>` (stages: read
  block k/n, tiles k/n, write), atomic JSON with `pid`, best effort. Cite
  https://github.com/YannChemin/MetaMonitor in every file that writes
  slots. Reuse `progress.c` from `i.sam3.opencl`.
- **Weights:** downloaded on the first run into
  `$HOME/models/hypersigma/` (`HSCL_MODELS` overrides the root), then
  read only from there (P1.4).
- **Offline:** apart from the first-run weight fetch (P1.4), done when the
  user first runs `hscl` after installing it (`hscl fetch` runs it on
  purpose; `hscl info` reports what is missing), `hscl` never
  touches the network. Input data comes from `$HOME/RSDATA` (imagery) and
  `$HOME/GISDATA` (labels, vectors); P0.5 uses the expeSiteAlpha cube already on
  disk, no Hyperion scene is fetched (decision 18 December 2026).
- **Git:** do not commit or push; the user commits.

Layout:

```
hypersigma_opencl/
  CMakeLists.txt  LICENSE  README.md  TODO.md  hscl.pc.in
  cmake/embed_kernels.cmake
  include/hscl.h                 public C API
  src/ocl.c                      device, profiles, program build, buffers, profiling
  src/kernels/*.cl               gemm (+epilogues), layernorm, attention_small,
                                 sample_attention, adaptive_pool1d, im2col/patch_embed,
                                 conv3x3, conv_transpose2x2, upsample_bilinear,
                                 pca_project, cosine_distance
  src/pth.c                      minimal torch-zip reader: stored zip entries +
                                 pickle subset (dict, OrderedDict, _rebuild_tensor_v2,
                                 persistent ids)
  src/convert.c                  .pth -> .hscl (encoder tensors only by default)
  src/weights.c                  .hscl reader (mmap), tensor table
  src/download.c                 first-run fetch into $HOME/models/hypersigma (libcurl)
  src/spat.c  src/spec.c         encoders
  src/denoise.c                  denoising graph (B)
  src/fusion.c                   generic fine-tuned SSFusion (C)
  src/preprocess.c               GDAL / GRASS raster3d read, band + GSD resampling,
                                 scaling, tiling, overlap blending
  src/heads.c                    k-means, k-NN, ridge/logistic probe, change, search
  src/labels.c                   label raster (GDAL) + polygons (OGR) for the
                                 probe (split off heads.c, as preprocess.c in P3)
  src/json.c  src/progress.c
  cli/hscl.c
  tools/pthshapes.py             names/shapes without torch
  tools/hscl-convert.py          reference converter (numpy only)
  tests/reference.py             PyTorch CPU reference, writes golden .npy dumps
  tests/test_*.c  tests/*_test.py
  python/hscl/__init__.py        ctypes binding: loads libhscl.so.0, numpy in/out
  python/hscl/_lib.py            prototypes (argtypes/restype), checked against
                                 hscl_abi_version() at import
  python/pyproject.toml          (Debian builds python3-hscl from it)
  python/tests/hscl_test.py      pytest
  doc/hscl.1  doc/denoise_graph.md
  debian/
```

## 5. Work plan

### P0: Reference harness (PyTorch CPU, test-only)

PyTorch is allowed in `tests/` only, never at run time.

1. Venv `tests/.venv` with torch (CPU wheel), timm, einops, numpy, scipy.
   Stub `mmengine.dist.get_dist_info` (returns `(0, 1)`) instead of
   installing OpenMMLab. Replace every `.cuda()` by CPU in a local copy of
   the model files under `tests/ref/` (do not edit `~/dev/HyperSIGMA`).
2. Load both base checkpoints into the *pretraining* encoders; print every
   key and shape; settle the spectral `pos_embed` question (2.3); write
   `doc/checkpoints.md`.
3. Trace the denoising graph (2.5) with the downloaded denoising checkpoint
   (download it at this step, 2 x 2.27 GB, after asking the user): ops,
   shapes, keys, unused keys. Write `doc/denoise_graph.md`.
4. Golden dumps (`tests/golden/*.npy`, fixed seeds, fp32) on: a random
   tile; a real 64 x 64 x 100 window of the expeSiteAlpha cube; every block output
   of both encoders; one `SampleAttention` block with random
   `sampling_offsets`; the full denoising forward on one 191-band tile.
   *Done 18 Dec 2026*: `tests/reference.py golden` writes 74 files +
   `manifest.json` (52 MB), bitwise reproducible across re-runs. Details:
   encoder goldens bypass `random_masking` and never add `pos_embed`
   (both encoders, verified P0.2); `sa_grids.npy` is the real
   `sampling_locations` `[2=(k,v), B*H=12, N=1024, P=8, 2]` captured from
   `F.grid_sample` (block 0 of `spat_encoder`, 32x32 ref grid); denoise
   goldens run the P0.3 stage-wise replay on the expeSiteAlpha window min-maxed to
   [0,1] and are asserted equal to `SSFusionFramework.forward()` (the
   range 0.395..0.621 in `doc/denoise_graph.md` is on the tracer's random
   input, not on expeSiteAlpha — the expeSiteAlpha output spans -0.015..0.917, PSNR(in,out)
   25.1 dB, fusion weights w saturate: 108/191 at 0, 24/191 at 1).
   expeSiteAlpha encoder goldens added 18 Dec 2026 after P0.5 picked the scale:
   `expeSiteAlpha400_*` (30 files) run both encoders on the golden window's
   400-1390 nm window at reflectance scaling (the `--scale`/`--bands`
   defaults), same no-masking path; total now 74 files, all deterministic.
   *expeSiteAlpha read path (verified 18 Dec 2026)*: the cube is only reachable
   through a GRASS 8.6 session — `grass expeSiteAlpha_drone/PERMANENT --exec
   python3` + `r3.what flags=z input=mosaic_final coordinates=e,n,...`
   (0.7 s for a 64 x 64 x 408 window, rows y-then-x, `east|north|b0..b407`,
   NULL = `*`). The standalone `libras3d` 0.1.3 (/usr/lib) does NOT open
   GRASS 8.6 `grid3/<map>/{cellhd,cell}` maps ("cannot find <map>"), so the
   P3 C reader must link grass86's raster3d lib or spawn `r3.what` (risk 7).
   Stored values are surface reflectance x 10 000 (per
   `grid3/mosaic_final/hyper.json`: HYSPEX, 411-2450 nm, 408 bands).
   Golden tile: x0=4235, y0=5098 (fully valid, values 154-5031); the NW
   corner is NULL — the mosaic has an irregular footprint.
5. Input-domain study (decides the default `--scale` and band window): on
   expeSiteAlpha windows only, compute the
   MAE reconstruction loss (75 % masking, `norm_pix_loss`, fixed mask
   seeds) for scalings {reflectance, reflectance x 10 000 / 4000,
   radiance-like} and for windows {400-1390, 900-1890, 1400-2390 nm}.
   Lower loss = closer to the pretraining domain. Record the table in
   `doc/input_domain.md`. Decision (18 December 2026): no Hyperion L1
   scene will be fetched (USGS EarthExplorer declined); the study runs on
   the expeSiteAlpha cube already on disk (`~/grassdata/expeSiteAlpha_drone`,
   `mosaic_final@PERMANENT`).
   *Done 18 Dec 2026*: `tests/input_domain.py` -> `doc/input_domain.md`
   (8 tiles from a 128 px validity probe + farthest-point sampling,
   spatial MAE with its checkpoint decoder, mask 0.75, `norm_pix_loss`,
   seed 1000+tile so all cells of a tile share the mask). Findings:
   `radiance-like` (stored/100, inputs O(10-50)) is catastrophically
   out of domain (loss 16-35 vs ~1) -> the pretraining input domain is
   O(1) and radiance-scale DNs are ruled out for the Hyperion stored
   values. Among fixed divisors `reflectance` (stored/10000) wins
   (mean rank 1.00, most stable across tiles; `raw/4000` second but
   unstable, per-tile std up to 0.16). Per-tile min-max ranks best
   overall (0.33) but is tile-adaptive, not a fixed divisor, and makes
   features tile-dependent - control only, it backs the denoising
   whole-cube min-max choice. **Decision: default `--scale` =
   reflectance; default band window 400-1390 nm (best under every
   scaling; `--bands hyperion:400`), ease-of-reconstruction caveat in
   the doc.**

### P1: Weights

1. `src/pth.c`: read the zip central directory (all entries are stored,
   method 0; reject anything else loudly), the pickle in
   `archive/data.pkl` (protocol 2 opcodes used by torch: `PROTO`,
   `EMPTY_DICT`, `MARK`, `BINUNICODE`, `BINPUT/GET`, `GLOBAL`, `REDUCE`,
   `TUPLE*`, `SETITEMS`, `BINPERSID`, `BININT*`, `NEWOBJ`, `BUILD`, `STOP`),
   map `_rebuild_tensor_v2(storage, offset, size, stride)` to (entry name
   `archive/data/<key>`, dtype, shape, strides). Skip `optimizer`,
   `scaler`, `args` objects without decoding them.
   *Done 18 Dec 2026*: faithful port of `~/dev/i.sam3.opencl/pth_loader.c`
   (zip64-capable central directory, pickle VM with `reduce`/
   `persistent_load`, root key order `state_dict` → `model` → `net`);
   F32/F16/BF16 reads, C64 rejected with `HSCL_E_UNSUPPORTED`; payload
   tensors read lazily, so opening a 2.2 GB checkpoint is fast. Error
   channel: public `hscl.h` codes + thread-local `hscl_errmsg()`;
   format problems unwind via setjmp/longjmp to one cleanup point.
2. Unit test: same names/shapes/bytes as `tools/pthshapes.py` + numpy.
   *Done 18 Dec 2026*: `tests/test_pth.py` — all 4 checkpoints: names/
   shapes match `pthshapes.py` line by line (root-key prefix included),
   1068 tensors bit-identical to torch, non-zip files rejected loudly.
   (`tools/pthshapes.py` fixed: `str(k)` for the integer keys inside
   the denoise checkpoints' `optimizer.state`.)
3. `src/convert.c`: write `.hscl` (header, tensor table, 64-byte aligned
   fp32 or fp16 data), encoder tensors only; `--keep-decoder` adds the MAE
   decoder. Strip the `module.` and `encoder.` prefixes as the authors'
   loaders do.
   *Done 18 Dec 2026*: format `HSCLFMT1` documented in `src/convert.h`
   (64-byte header, 216-byte entries, 64-byte aligned data; header and
   table rewritten last so a failed file is never half-valid); fp16 is
   round-to-nearest-even, bit-identical to torch `.half()`. All 4
   `.hscl` files written to `~/models/hypersigma/` and independently
   parsed by `tests/test_convert.py` (numpy): 151/149/556/556 tensors.
4. First-run download (`src/download.c`, libcurl):
   - files from `https://huggingface.co/WHU-Sigma/HyperSIGMA/resolve/<rev>/<file>`
     with the revision pinned (e0567395f at time of writing);
   - into `$HOME/models/hypersigma/` (reuse the files already fetched
     there by `~/models/fetch_geovision_items.sh`);
   - `.part` file, HTTP Range resume, size and sha256 checked against the
     LFS oid from the tree API, then rename;
   - MetaMonitor slot `hscl-download-<file>`;
   - `--no-download` / `HSCL_OFFLINE=1` fail loudly if a file is missing;
   - conversion to `.hscl` runs once after the download; the `.pth` is
     kept (the user may delete it).
   - The denoising files are fetched only when `hscl denoise` first runs,
     and print their size before starting.

   *Done 18 Dec 2026 (library)*: `hscl_fetch()` / `hscl_fetch_custom()`
   — pinned table (file, repo path, size, LFS sha256) cross-checked
   against the tree API at rev e0567395f; flock-guarded `.part` +
   Range resume (a server ignoring the Range restarts cleanly); built-in
   FIPS 180-4 SHA-256 (verified against the standard vectors); a valid
   cache returns without any network, a corrupt cache is refused and
   left untouched; `HSCL_OFFLINE=1` fails with the new `HSCL_E_OFFLINE`
   (-8); MetaMonitor slot `hscl-download-<stem>` written best-effort.
   `tests/test_download.py` exercises all of it against a local
   Range-capable fixture server plus the real cached spat checkpoint.
   CLI wiring (`hscl fetch`, `--no-download`, post-download conversion,
   denoise-on-demand) comes with the P9 CLI; the library is ready.

### P2: Core kernels (each with a C unit test against numpy)

- GEMM with fused epilogues (bias, GELU-erf, residual add, fp16 store),
  starting from `i.sam3.opencl` `gemm_big`; check SIMD width and spills
  with `ocloc` before adopting any variant.
  *Done 19 Dec 2026*: `src/kernels.cl` carries `gemm` (64 x 64 tile,
  generic), `gemm_big` (128 x 128 tile, float4 register blocks; the
  i.sam3 contract "K, lda, ldb and all A/B offsets/strides multiples
  of 4" is kept) and the PoCL-friendly `gemm_cpu_t` / `gemm_cpu_n`;
  all share the epilogue `act(alpha * A op B + bias) + R`, batched
  strides and fp16 tensor storage (`-DHSCL_F16`: vload_half +
  implicit half->float, vstore_half RNE; no `convert_half4`, which
  PoCL lacks). ocloc (xe-lp family): `gemm_big` SIMD8, 128 regs,
  ~1 spill; no warnings on the other kernels. `src/ocl.c/h`: device
  selection ported from i.sam3 (profiles auto/cpu/igpu/dgpu/egpu,
  forced profile fails loudly, build log in the error message,
  `HSCL_DEBUG` logs the choice, `HSCL_PROFILE_KERNELS` hook).
- LayerNorm (eps 1e-6), optionally fused with the residual add.
  *Done 19 Dec 2026*: `layernorm` kernel, one work-group per row,
  optional affine and fused residual.
- `attention_small`: N <= 128, head dim 64 or 80, one work-group per
  (tile, head), scores in local memory.
  *Done 19 Dec 2026*: local memory holds only the N x N score matrix
  (16 KiB at N=64, 40 KiB at N=100 — Q+K+V+scores together would not
  fit the 64 KiB iGPU limit at N=100); each work-item streams its own
  query rows through K (softmax in place, then V), no barriers inside
  the row loop. Tested against the pretraining shapes 2x64 h12 d64,
  1x100 h12 d64 and a 1x48 h8 d80 variant.
- `sample_attention` (2.4): bilinear gather with zero padding, softmax over
  P, weighted sum; exact `align_corners=False` coordinates.
  *Done 19 Dec 2026*: one work-group per (tile, token, head), local =
  q_s + ks/vs (P x head_dim each) + P scores, four barriers; PyTorch's
  per-corner zero padding pinned down empirically against
  `grid_sample` (an out-of-bounds corner contributes weight x 0 while
  the in-bounds corners still count — zeroing the whole sample is
  wrong). Tested 1x16 h4 d16 p8 and 1x64 h12 d64 p8 with offsets in
  [-2, 2) so the padding path runs.
- Patch embedding as GEMM over 8 x 8 x 100 = 6 400-long rows (no im2col
  copy: index the cube tile directly).
- `adaptive_pool1d` (exact PyTorch bins), `conv3x3` (direct, or im2col +
  GEMM, whichever measures faster), `conv_transpose2x2` stride 2,
  `upsample_bilinear` with `align_corners=True`.
  *Done 19 Dec 2026 (correctness)*: `adaptive_pool1d` (PyTorch bins
  floor(i*L/O) .. ceil((i+1)*L/O)), direct `conv3x3` (p1, NCHW,
  PyTorch [Cout, Cin, 3, 3]), `conv_transpose2x2` (k2 s2, PyTorch
  [Cin, Cout, 2, 2], the up1 shape) and `upsample_bilinear`
  (align_corners=True, 1-pixel axes and non-integer ratios tested).
  The direct conv3x3 is the first version to benchmark in P10 against
  im2col + GEMM.
- `pca_project`, `cosine_distance` for the products.
  *Done 19 Dec 2026*: `cosine_sim` (row-wise dot/(|a||b|)); PCA
  projection needs no kernel of its own — it is `gemm` against the
  component matrix (transb=1), exercised by the GEMM tests.

  Test harness: `tests/test_kernels.c` (26 checks on GPU profiles, 24
  under the cpu profile: every kernel against a double-precision host
  reference; fp16 runs quantise every host input first, so kernel and
  reference see identical values; tolerances 1e-5 fp32 / 2e-3 fp16 vs
  max(1, max|v|)) driven by `tests/test_kernels.py`, which additionally
  recomputes the GEMM case with numpy from the dumped inputs
  (`--emit-gemm`). All checks pass on Iris Xe (igpu) in fp32 and fp16;
  the forced cpu profile (PoCL) runs 24 — the barrier `layernorm` is
  skipped there because PoCL's small-grid path crashes on it, and
  `layernorm_cpu` (no local memory) covers both shapes on every
  profile. `ocloc` (xe-lp family, fp32 and fp16): `gemm_big` SIMD8,
  128 regs, ~1 spill; no warnings on any other kernel, including the
  two attention kernels.

### P3: Preprocessing & input

- Read GeoTIFF/ENVI through GDAL and GRASS raster3d through the raster3d
  API, streaming **tile-aligned spatial columns over all bands** (never band
  planes; see the raster3d note in `~/.claude/CLAUDE.md`).
  *Done 19 Dec 2026*: `src/reader.c/h`. GDAL backend (`gdal_read_impl`):
  per-band `GDALRasterIO` scatter into `[y][x][z]`, per-band nodata -> NaN,
  north-up non-rotated GeoTransform -> georef, ENVI wavelengths/FWHM from a
  companion `.hdr` (`envi_header_list`, brace-aware) or a `WAVELENGTH`
  metadata item on any driver. GRASS backend (`grass_read_impl`): links the
  grass86-bundled `libgrass_g3d`+`libgrass_gis` (standalone libras3d cannot
  open GRASS 8.6 `grid3/`), bootstraps a self-written temp GISRC +
  `GISRC`/`GISBASE` env + `G_gisinit()`, bridges `G_fatal_error` via
  `G_fatal_longjmp`/`setjmp` and captures the G-/rast3d error channels
  (`G_set_error_routine` only for a session we own). Tile streaming ports
  the validated prototype: seed full tile dims first
  (`Rast3d_compute_clipped_tile_dimensions` returns early for interior
  tiles), `Rast3d_read_tile(map, idx, buf, FCELL_TYPE)` into `[z][y][x]`,
  null-check per voxel, emit `[y][x][z]` float32 with NaN for NULL;
  `Rast3d_xdrTile2tile`'s `type` arg drives DCELL->FCELL conversion and
  pads clipped regions with NULLs. One GRASS location bootstrap per process
  (`G__gisinit` is a no-op after the first call — documented limitation).
  Bit-identical to the P0.4 golden 64x64x408 expeSiteAlpha window (369 tiles, ~1 s).
  `HSCL_WITH_GRASS` (default ON) auto-detects `/usr/local/grass86`, else
  warns and disables; test RUNPATH = `${HSCL_GRASS_PREFIX}/lib`.
- Band resampling to a target grid with Gaussian spectral response
  (centre, FWHM from the cube metadata):
  - `--bands hyperion:<start_nm>`: 100 bands at Hyperion centres from
    `<start_nm>` (default from P0.5);
  - `--bands window:<first>-<last>`: 100 contiguous native bands;
  - `--bands hydice`: the 191 HYDICE WDC centres for denoising (list in
    `src/hydice_bands.h`, taken from the WDC dataset metadata);
  - fail loudly when the cube does not cover the requested range.
  *Done 19 Dec 2026*: `src/spectral.c/h` + `src/hyperion_bands.h` (242-band
  table, three-way verified; uncalibrated B1-7/B58-76/B225-242 skipped, so
  `hyperion:400` = B8..B57 + B77..B126 = 426.82-1406.84 nm, 100 bands; the
  B57->B77 step crosses the VNIR/SWIR overlap backwards, by design) and
  `src/hydice_bands.h` (191 WDC centres, 401.288-2473.16 nm). Gaussian SRF
  overlap-integral resample (`hscl_spec_resample`, rows normalised to sum 1,
  accumulated in double then stored float32 so distant target/source pairs
  cannot underflow a whole row; delta-source fallback when FWHM is NULL);
  strict coverage — every target centre must lie in `[src0, srcn]` or fail
  `HSCL_E_RANGE` (hydice's 2473.16 nm > expeSiteAlpha's 2449.67 nm, so `hydice` fails
  on expeSiteAlpha by design). `window:<a>-<b>` selects the inclusive native band
  range then even-spaces to the output count with numpy-exact rounding
  (`step=(sel_last-sel0)/(n-1)`, `rint` half-to-even, last index exact);
  `select:<n>` even-spaces over the full range (reproduces the idx100/idx191
  goldens, needed by P8's expeSiteAlpha->191 denoise path). Reflectance commutes with
  selection (element-wise), so golden reproduction is bit-exact.
- `--gsd <m>`: block-mean downsampling before tiling (drone data).
  *Done 19 Dec 2026*: `hscl_prep_gsd` — factor `lround(target/native_ew_res)`,
  1 = no-op; NaN check is per (block, band) so a per-pixel mask survives;
  edge blocks average the in-range pixels only.
- `--scale` per 2.1/P0.5; denoising uses whole-cube min-max and keeps the
  min/max to undo it.
  *Done 19 Dec 2026*: `hscl_prep_scale` — `HSCL_SCALE_NONE` /
  `REFLECTANCE` (stored/10000, bit-exact with the golden) / `MINMAX`
  (records float32-exact vmin/vmax for the denoise undo; denominator
  reproduced as `float(vmax - vmin)` in double then cast, matching the
  golden's NEP-50 op order bit-for-bit). Pipeline order read -> gsd ->
  bands -> scale -> tile; minmax is computed after resampling (the golden
  takes vmin/vmax on the selected tile).
- Tiling 64 x 64 with `--overlap` (default 16 px for dense products and
  denoising); cosine-window blending on output; nodata mask carried
  through; edge tiles padded by reflection.
  *Done 19 Dec 2026*: `hscl_prep_tile` / `hscl_prep_assemble` — stride =
  tile - overlap, right/bottom overflow padded by numpy "symmetric"
  reflection (edge pixel duplicated, period 2n fold for any depth);
  raised-cosine cross-fade weights sum to 1 pairwise where at most two
  tiles cover a pixel (overlap <= tile/2; the last tiles overflow into the
  padding yet still cross-fade with their predecessor — the ramp-down test
  is neighbour existence, not "tile fits in canvas"). Assembly normalises by
  the weight sum, so the round-trip is a valid weighted average for any
  overlap and every canvas pixel gets real (non-padded) data from >=1 tile
  (no NaN leakage). Hann weights sum to 1 to ~1e-15 in double.

  Test harness: `tests/test_spectral.c` (built-in checks + `--emit-window`/
  `--emit-hyperion`/`--emit-resample` numpy cross-check modes), driven by
  `tests/test_spectral.py` (the resample reference uses per-element
  `math.exp`, the same glibc the C binary links — numpy's vectorised exp
  differs by an ulp at the float64 underflow boundary and flips whole far
  rows). `tests/test_prep.c` (built-in scale/gsd/bands/tile/assemble checks
  + `--roundtrip` and `--pipeline` emit modes), driven by `tests/test_prep.py`
  (weight sums == 1, reflect round-trip against a numpy reimplementation).
  `tests/test_reader.c` (ENVI/GTiff fixtures + `--file`/`--grass` dumps),
  driven by `tests/test_reader.py`: ENVI/GTiff round-trips, error cases
  (missing file -1, missing GRASS map -4, window out of range -6), the GRASS
  golden bit-compare, and the read->bands->scale pipeline against the
  `expeSiteAlpha400_input` / `expeSiteAlpha_win191` / `expeSiteAlpha_win100` / `denoise_in` goldens
  (bit-exact; `denoise_in` = select:191 -> reflectance -> whole-window
  min-max). Skipped when the expeSiteAlpha location or a golden is absent. All pass.

### P4: Spatial encoder

Patch embed -> + pos_embed -> 12 blocks -> norm; batch of tiles per launch.
Test every block against P0.4 dumps (Section 6).
*Done 19 Dec 2026*: `src/spat.c/h` (internal; the public API stays P9).
The reference path is `forward_encoder` with masking bypassed — and
**without** pos_embed (this section's "+ pos_embed" names the module
parameter; the pretraining forward never adds it, P0.2). Every stage is
a P2 kernel: patch embed = host im2col (token n at grid (n/8, n%8),
patch vector channel-major, the Conv2d weight layout) + one GEMM for
the whole batch (M = B * 64 rows: the "batch of tiles per launch");
block = LayerNorm -> qkv GEMM + bias -> `attention_small` (global MHSA,
12 heads x 64, scale 64^-0.5, 16 KiB local score matrix) -> proj GEMM +
bias + residual epilogue -> LayerNorm -> fc1 GEMM + bias + GELU-erf ->
fc2 GEMM + bias + residual; final LayerNorm -> tokens. LayerNorm eps is
1e-6 (`partial(nn.LayerNorm, eps=1e-6)` in the reference, NOT the
PyTorch default 1e-5); the residual streams ping-pong between two
scratch buffers, so no GEMM reads and writes the same buffer. Kernel
choice: cpu profile -> `gemm_cpu_t` / `layernorm_cpu` (PoCL), else
`gemm_big` (every encoder shape meets the multiples-of-4 contract) /
`layernorm` (barrier). Weights load through `pth_open` (names per
doc/checkpoints.md, defensive `module.`/`encoder.` stripping, shape
validation) and upload in the tensor precision; the new
`hscl_ocl_write_f32`/`hscl_ocl_read_f32` backend helpers convert at the
buffer boundary (`upload_f32` refactored onto `write_f32`) — the stage
dumps initially read float-sized bytes out of the half buffers and
segfaulted under fp16 until `read_f32` landed.
Test harness: `tests/test_spat.c` (runs the encoder on a raw NCHW
input, dumps all 14 stages as raw float32), driven by
`tests/test_spat.py` on both golden chains (`rand_input` and the real
`expeSiteAlpha400_input`): fp32 per-stage rel L2 <= 2.4e-6 (tolerance 1e-4),
tokens rel L2 2.2e-6 (tolerance 5e-4) with min per-token cosine
1.000000 (tolerance 0.9999); fp16 min token cosine 0.999999 (tolerance
0.999 — Section 6 constrains only the final tokens under fp16); a
batched B = 2 run is bit-identical to two B = 1 runs (each element's
accumulation order is independent of the GEMM tiling); auto (iGPU) and
forced cpu (PoCL) profiles both pass on both chains.

### P5: Spectral encoder

Flatten -> adaptive pool -> `spat_map` -> + pos_embed -> 12 blocks -> norm.
Same tests.
*Done 19 Dec 2026*: the 12-block stack is identical to P4 (same
`blocks.i.*` names/shapes, eps 1e-6, no gamma), so it moved into a new
shared module `src/vit.c/h` - weight load (`hscl_vit_load_tensor` /
`hscl_vit_blks_load`), the run scratch, the three kernel launches and
`hscl_vit_run_blocks` (the block loop with the ping-pong residual);
`src/spat.c` is now the spatial front end (im2col + patch GEMM) and
`src/spec.c` the spectral one, both thin. The refactor is validated by
`test_spat.py` staying green (per-stage rel L2, token cosine, bitwise
B=2 batching, fp16, cpu profile). The spectral front end is one GEMM:
NUM_TOKENS = in_chans = 100 makes the `AdaptiveAvgPool1d` band pooling
the **identity**, so `patch_embed`'s flatten+transpose is a bit-exact
transpose view of the NCHW input (checked bitwise against the
`spec_flat` golden) and `spat_map` (Linear 4096 -> 768) consumes the
input rows directly - no im2col. The pos_embed in the checkpoint is
present but `forward_encoder` never adds it (P0.2), as in P4. Test
harness mirrors P4 (`tests/test_spec.c` dumps map/block00..11/tokens,
`tests/test_spec.py` drives both golden chains): fp32 per-stage rel L2
<= 4.2e-6 (tolerance 1e-4), tokens rel L2 3.2e-6 (tolerance 5e-4) with
min per-token cosine 1.000000 (tolerance 0.9999); fp16 min token
cosine 0.999995 (tolerance 0.999); a batched B = 2 run is bit-identical
to two B = 1 runs; auto (iGPU) and forced cpu (PoCL) profiles both pass
on both chains. Full suite 9/9.

### P6: Feature products

- `hscl features`: per-tile embeddings (`.npy` + JSON index of tile
  windows and georeferencing), dense maps (spatial tokens upsampled
  bilinearly to pixels; spectral tokens pooled to one vector per tile),
  optional PCA to k on the device, written as GeoTIFF or raster3d.
- Spatial + spectral concatenation option (`--encoders spat,spec`).

*Done 19 Dec 2026*: `src/features.c/h` + `src/pca.c/h` (internal; the
public API stays P9). Pipeline: prep in place (gsd -> bands -> scale,
the documented order) -> 64x64 tiling (mirror-padded, raised-cosine
overlap weights; a tile size other than 64 is rejected - the encoders
are 64x64 models) -> per batch of tiles: HWC->NCHW transpose with
NaN->0 fill plus a per-pixel validity mask, `hscl_spat_run` /
`hscl_spec_run` (the P4/P5 encoders, chunked batches) -> the products:
spat tokens [ntiles, 64, 768] and spec tokens [ntiles, 100, 768]
(`.npy` v1.0), the per-tile mean-pooled [768] vectors and their concat
[1536] fused vector (the confirmed `--encoders spat,spec` shape: both
per-tile token sets kept *and* the fused vector), the spatial dense map
(token 8x8 grid -> `upsample_bilinear` to 64x64 -> scattered with the
same raised-cosine weights as the tiling, nodata where no valid tile
contributes; GeoTIFF via GDAL - the confirmed format, raster3d
deferred - with the north-up geotransform, NaN -> sentinel nodata and
HSCL_SOURCE/HSCL_BANDS metadata; no fabricated WKT CRS, proj/zone/
source recorded in the JSON index), and a JSON index of tile windows /
validity / georeferencing / shapes. Optional PCA: a cyclic Jacobi
eigen-decomposition (double precision, pure C - no new dependency; the
one bug it took: the row mix must be J^T A J, not J A J) of the
per-tile pooled spat features, k capped at min(k, 768, ntiles - 1);
the dense-map projection is one chunked GEMM on the device (W =
components, bias = -components @ mean folds in the centering, NaN
pixels zero-filled for the GEMM and re-masked afterwards).
MetaMonitor slot `hscl-features-<pid>` (the download.c pattern, best
effort). Test harness: `tests/test_features.c` (runs the pipeline on a
raw [H, W, 100] cube, dumps every product, and reads the GeoTIFF back
through GDAL - the venv has no GDAL bindings), driven by
`tests/test_features.py` on synthetic deterministic cubes: single
64x64 tile - tokens bitwise equal to direct test_spat / test_spec runs
on the same NCHW input, dense map vs the float64 bilinear reference
rel L2 2.0e-7 (tolerance 1e-5); multi-tile 80x100, overlap 16, interior
nodata block - tile grid/windows, tokens bitwise vs a direct B = 6
run, raised-cosine blend reference (rel L2 <= 1e-4), validity mask
exact (nodata propagation), pooled/fused vectors, PCA eigenvalues vs
numpy's eigvalsh (<= 1e-5) + orthonormal components + device
projection consistency (rel L2 <= 1e-4, NaN re-masking), k capped at
ntiles - 1; spec-only run - no dense/fused products, JSON shapes list
only what exists; gsd wiring - 64x64 at 2 m -> 32x32 at 4 m (the
any-source-NaN block rule, doubled geotransform); .npy/JSON/GeoTIFF
round-trips bitwise (geotransform, nodata sentinel, HSCL_SOURCE); auto
(iGPU) and forced cpu (PoCL) profiles. Full suite 10/10.

### P7: Host heads

- `hscl cluster`: k-means (k-means++ init, fixed seed) on embeddings.
- `hscl probe`: label raster or vector polygons -> per-tile or per-pixel
  labels -> ridge / multinomial logistic regression (L2, closed form or
  L-BFGS in C) -> class map + confusion matrix on a held-out split; k-NN
  as an alternative.
- `hscl change`: two dates co-registered on the same grid -> cosine
  distance map.
- `hscl search`: query pixel/polygon -> cosine similarity map.

  *Done 19 Dec 2026*: `src/heads.c/h` (the five heads) + `src/labels.c/h`
  (label inputs; split from the TODO's single `heads.c` as in P3's
  `preprocess.c`). Host-only by design - no OpenCL, no file IO, no
  MetaMonitor - pure computation on borrowed `hscl_mat_t {n, dim, data,
  valid}` (invalid rows: skipped by the fits, label -1 / NaN outputs);
  the public API surface stays for P9. k-means: cosine (unit-norm rows,
  spherical) default with `--euclidean`, k-means++ init on a fixed
  splitmix64 seed, Lloyd to a fixed point, empty clusters keep their
  centre, inertia in the working space. Probe: ridge closed form
  (normal equations + Cholesky, intercept last and unpenalised),
  multinomial logistic (L-BFGS m = 10, two-loop, Armijo backtracking,
  mean NLL + lambda/2 on the feature weights; the analytic gradient is
  public for the finite-difference test), k-NN (cosine top-k bounded
  insertion, (sim desc, idx asc), uniform or 1/(1 - sim + 1e-3) votes).
  Labels: single-band raster via GDAL (NaN / negative -> -1) and OGR
  polygons (GeoJSON / shapefile, north-up gt required, even-odd ray
  cast at pixel centres, holes included, later features overwrite,
  field or constant class, null skips); per-tile majority vote (ties
  smallest class). Change / search: `1 - cos` / `cos` with NaN on
  invalid or zero-norm rows. Tests: `tests/test_heads.c` +
  `tests/test_heads.py` (numpy / scipy references: multi-start Lloyd
  fixed points, normal equations, L-BFGS-B loss bound + FD gradient,
  exact ray-cast replica, GDAL round-trip through the binary's
  `mklabels` since the venv has no GDAL bindings, plus a cube ->
  features -> polygons -> probes -> k-means end-to-end). Two real bugs
  caught by the suite: a top-k insertion that left holes in the index
  array, and a Cholesky back-substitution reading the unfactored upper
  triangle. Full suite 11/11.

### P8: Denoising (B)

Implement the graph of `doc/denoise_graph.md`; tile with overlap and
blend; undo the min-max; optional inverse band resampling to the native
grid (`--to-native`, Gaussian interpolation; flagged as approximate in the
output metadata). Validate on the WDC test cases from
`HyperSIGMA_Datasets` only if the user wants that dataset downloaded;
otherwise on synthetic noise added to a expeSiteAlpha window resampled to HYDICE
bands (PSNR / SAM against the clean input).

  *Done 20 Dec 2026*: `src/denoise.c/h` (internal; the public API
  stays P9). The full `doc/denoise_graph.md` graph in fp32: min-max
  wrap (stats over the cube's valid voxels, NaN re-masked) -> spatial
  encoder (12 blocks, 32x32 ref grid, 12 heads, d 768) -> conv-transpose
  up1 (32->64) -> adapter (4 blocks, d 191, 64x64 ref grid) -> spectral
  route (pool1d 191->100 bands, 12 blocks on a 10x10 grid, l1 768->128,
  pos-embed added like upstream) -> fusion sigmoid w [191] -> ss_scale
  residual -> min-max undo. `hscl_denoise_cube()`: whole-cube min-max,
  64x64 tiles with overlap and the raised-cosine blend (src/prep.h),
  NaN blocks re-masked, `--to-native` inverse band resampling (Gaussian
  interpolation through the P3 spectral path, source SRF the cube's own
  metadata falling back to the HYDICE grid, output flagged approximate).
  Attention: batched per-head gemm + one [heads*N, N] score buffer
  (spat/spec/adsp); the adapter's 4096-token block runs heads
  sequentially. Two real bugs caught by the golden stage dumps: a
  `softmax_rows` race (missing barrier between the max read and the
  partial-sum write; a standalone [12288x1024] run went 1752 -> 0 bad
  rows) and the att GEMM writing `ahd` columns per head instead of `hd`
  (OOB reads) with its per-head output stride riding the batch stride
  family the nb1 = 1 contract ignores. Validation, synthetic noise
  only (no WDC download): the graph is contractive - its output sits at
  the model's reconstruction floor (~25 dB PSNR, ~8.6 deg SAM on the
  expeSiteAlpha window) whatever the noise level, beating the noisy input only
  when the noise dominates (sigma 0.1: 24.96 vs 20.28 dB); golden
  stages out rel L2 9.4e-7 fp32 auto (w exact), 8.7e-7 cpu, 3.1e-4
  fp16; pipeline checks: exact NaN re-mask, bitwise-deterministic
  reruns, a single 64x64 cube bitwise identical to the --run path,
  81-band --to-native flagged approximate. `tests/test_denoise.py`.
  Full suite 12/12.

### P9: Interfaces

All work lives in `libhscl`; `cli/hscl.c` and the Python module only parse
arguments and call it. Follow the shape of `~/dev/sam3_opencl/include/sam3cl.h`
(context / model / image / params objects, `*_options_default()`
initialisers, `char *err, size_t errlen` on every call that can fail,
progress and log callbacks).

1. **C API (`include/hscl.h`)**, opaque handles, C11, `extern "C"` guard:
   - versions: `hscl_version()` (string), `hscl_abi_version()` (int,
     bumped with the SONAME on any incompatible change);
   - context: `hscl_ctx_options_default`, `hscl_ctx_create(opts, err,
     errlen)`, `hscl_ctx_destroy`, `hscl_ctx_device_name`,
     `hscl_ctx_profile`, `hscl_ctx_profile_reason`, `hscl_list_devices`,
     `hscl_profile_parse`, `hscl_precision_parse`;
   - weights: `hscl_default_models_dir`, `hscl_weights_status(variant,
     &status)` (present / missing / unconverted), `hscl_fetch(variant,
     progress, user, err, errlen)` (P1.4; refused when `HSCL_OFFLINE=1`);
   - models: `hscl_model_load(ctx, kind, variant, opts, err, errlen)` with
     kind `HSCL_SPAT`, `HSCL_SPEC`, `HSCL_DENOISE_GAUSSIAN`,
     `HSCL_DENOISE_COMPLEX`, `HSCL_FUSION` (C); `hscl_model_free`;
     `hscl_model_info` (width, depth, tokens, bands expected);
   - cubes: `hscl_cube_read(path, read_opts, &cube, err, errlen)` (GDAL /
     GRASS raster3d, P3), `hscl_cube_from_array(float *data, bands, rows,
     cols, layout, wavelengths, fwhm, &cube)` with **no copy** when the
     caller's buffer is suitable (Python numpy), `hscl_cube_free`,
     georeferencing getters;
   - preprocessing: `hscl_prep_options_default`, `hscl_prepare(cube,
     prep_opts, &prepared)` (band grid, GSD, scale, tiling);
   - run: `hscl_features(model, prepared, feat_opts, &features)` (tokens,
     dense maps, PCA), `hscl_denoise(model, prepared, out_cube)`;
     results exposed as typed arrays (`const float *data`, shape, strides)
     owned by the library and freed by `hscl_features_free`;
   - heads: `hscl_kmeans`, `hscl_probe_fit` / `hscl_probe_predict`,
     `hscl_change`, `hscl_similarity` on feature arrays;
   - writers: `hscl_write_geotiff`, `hscl_write_npy`, `hscl_write_json`;
   - callbacks: `hscl_progress_fn(void *user, double fraction, const char
     *stage)`, `hscl_log_fn(void *user, int level, const char *msg)`,
     set per context; MetaMonitor reporting is a default progress sink
     that callers can turn off (`opts.metamonitor = 0`).
   - Rules: no global state (two contexts in one process work); thread-safe
     across contexts; no `exit()` or printing to stdout from the library;
     symbols exported only with an `hscl_` prefix
     (`-fvisibility=hidden` + an export macro); errors as negative
     `HSCL_E*` codes plus the message buffer.
   *Done 20 Dec 2026*: `include/hscl.h` (64 exported symbols,
   `nm -D`-verified) + `src/api.c`; build split into an OBJECT lib
   (`-fvisibility=hidden`, PIC), `libhscl_core.a` (tests link internal
   symbols) and `libhscl.so.0` (VERSION 0.1.0). The public smoke test
   exercises every object; the C example of `doc/libhscl.3` compiles and
   runs against a staged install.
2. **CLI** `hscl`: subcommands of Section 0, `--json`, `hscl selftest`
   (runs the golden tests shipped in `/usr/share/hscl/selftest`),
   `hscl info` (version, ABI, device, profile, weights present), `hscl
   fetch`.
   *Done 20 Dec 2026*: `cli/hscl.c` — info / fetch / selftest (6 built-in
   checks that run anywhere) / features / denoise / cluster / probe /
   change / search, `--json` one document on stdout, products
   `<outdir>/<stem>.*`; a thin layer over the public API only. Exercised
   end to end incl. the error paths (unknown subcommand / option, missing
   file rc=1, bad `--model`, k out of range).
3. **Python module `hscl`**:
   - finds `libhscl.so.0` with `ctypes.util.find_library("hscl")`, or
     `HSCL_LIBRARY`; checks `hscl_abi_version()` against the version it
     was written for and fails loudly on a mismatch;
   - Pythonic layer: `hscl.Context(profile=..., precision=...)`,
     `ctx.load("spat"|"spec"|"denoise-gaussian"|...)`,
     `hscl.Cube.read(path)` / `hscl.Cube.from_array(ndarray, wavelengths,
     fwhm)`, `model.features(cube, **opts) -> numpy`,
     `model.denoise(cube) -> numpy`, `hscl.kmeans(...)`,
     `hscl.probe(...)`; context managers free the handles;
   - numpy arrays passed by pointer (C-contiguous float32, converted once
     if not); results wrapped as numpy views over library memory, kept
     alive by a reference to their owner, or copied on request;
   - C exceptions become `hscl.Error` with the library message; the
     progress callback can be a Python callable;
   - pytest suite in `python/tests/` on the golden dumps.
   *Done 20 Dec 2026*: `python/hscl/` (`_lib.py` ctypes declarations of
   all 64 symbols, `__init__.py`: Context / Model / Cube / Prepared /
   Features / KmeansResult / Probe / Labels + module heads, ABI check at
   import, numpy views kept alive by owner refs) + `python/pyproject.toml`
   (wheel builds) + `python/tests/` (16 pytest tests: device-free always,
   encoder / denoise goldens gated, fp32 tolerances of the C drivers;
   all 16 pass).
4. **pkg-config** `hscl.pc` (Cflags, Libs) and a CMake config
   (`find_package(hscl)`), as yolocl.
   *Done 20 Dec 2026*: `hscl.pc.in`, `cmake/hsclConfig.cmake.in`; a
   staged install + a `find_package(hscl)` test project link and run.
5. **Docs**: `doc/hscl.1`, `doc/libhscl.3` (API overview with a C example),
   README sections for C and Python with a minimal example each.
   *Done 20 Dec 2026*: both man pages render warning-free and install to
   `mandir`; the C example of `libhscl.3` compiles (`-Wall` clean) and
   runs; README gained Build / Command line / C / Python sections.

### P10: Performance (on mains power, `upower` logged)

Profile per kernel; batch size sweep (tiles per launch); fp16 vs fp32;
NEO vs rusticl vs PoCL `cpu` profile. Target for base, both encoders:
at least 20 tiles/s on Iris Xe with NEO.

*Done 20 Dec 2026 (measurements; target not met, see below)*:
- per-kernel profiling implemented: `HSCL_PROFILE_KERNELS=1` creates the
  queue with `CL_QUEUE_PROFILING_ENABLE`, `hscl_ocl_launch()` (all 9
  launch sites routed through it) waits each event and accumulates the
  GPU time per kernel name; `hscl_ctx_destroy()` reports the table
  through the context's log callback. `HSCL_PLATFORM` restricts device
  selection to one platform name (dev/bench aid).
- harness: `tools/bench.c` (public API only; TSV out: platform, device,
  precision, batch, size, tiles, median/best wall, tiles/s; `--stages`
  timestamps the pipeline stages) + `tools/bench_sweep.sh` (AC state and
  loadavg logged on every line; all 30 sweep runs on mains).
- results (256x256 = 16 tiles, both base encoders, `doc/performance.md`,
  raw TSV `doc/bench_sweep_2026-12-20.tsv`): best **11.0 tiles/s**
  (NEO, fp32, batch 8). Batch 1->8 buys ~1.7x, 8->16 saturates. fp16:
  ~9% less GPU time but flat-to-worse wall (half kernels not vectorised
  enough to pay for themselves). Platform ranking NEO 11.0 / rusticl 3.4
  (`RUSTICL_ENABLE=iris` needed to expose the GPU) / PoCL-cpu 1.6.
- split at the best config: `gemm_big` 69% of GPU time, `attention_small`
  29%; GPU 932 ms vs wall 1452 ms -> ~520 ms/run of per-launch
  `clFinish` serialisation.
- the 20 tiles/s target is **not met** (11.0): pipelining the launches
  would reach the ~17 tiles/s GPU floor; beating it needs ~15% faster
  gemm/attention kernels. Left as a decision for the next phase rather
  than silently dropped.
- regression: C suite 12/12 and Python suite 16/16 pass after the
  launch-site refactor.

*P10b (20 Dec 2026, session 2) - target pursued, then closed with
evidence; see `doc/performance.md` § "P10b"*:
- launch pipelining **kept**: the vit wrappers enqueue without draining
  (contract documented in vit.c); every public call still ends in a
  blocking read, denoise unaffected; clean-run best 11.1 -> 12.5
  tiles/s; 12/12 + 16/16 green.
- a 64x64-tile `gemm_mid` for the under-filled N = 768 GEMMs was
  implemented and A/B-forced over 3 interleaved rounds: a uniform ~10-15%
  **loss** - the GEMMs are weight-bandwidth-bound, not occupancy-bound.
  Removed again; the negative result is documented.
- tiles/s is flat (10.4-12.5) from 16 to 256 tiles: the ~10-12 tiles/s
  ceiling is size-independent GPU saturation, not overhead.
- ~2x kernel throughput (the only way to 20 tiles/s) is out of reach
  within the goldens: native half2 (~3e-2) / int8-dp4a (~1e-2)
  accumulation exceed the 5e-4 rel-L2 budget by 20-60x; fp16-with-fp32-
  accumulation is already the safe optimum; the spectral attention shape
  cannot cache K/V in local memory (40 + 51 KiB > 64 KiB) and a perfect
  attention rewrite would leave the GEMM-bound floor anyway.
- the machine cannot validate such a target regardless: concurrent
  sessions put loadavg at 3-4/8 and identical binaries measured 1.37 s
  and 3.28 s median minutes apart (12x spread on single launches).
- **Decision needed** (options in doc/performance.md): accept ~12
  tiles/s as the P10 baseline, relax the precision policy to allow a
  half2/int8 GEMM, or retarget the number to stronger hardware. P11
  (packaging) is unaffected by the choice.
- *Decision 20 Dec 2026 (session 2): option 1 - ~12 tiles/s (NEO, fp32,
  batch 8, pipelined) is the P10 baseline on this machine; the 20
  tiles/s figure is re-targeted to stronger hardware or a precision-
  policy change, whichever comes first. P10 closed.*

### P11: Packaging

As `~/dev/yolo_opencl/debian` and `~/dev/sam3_opencl/debian`:

| Package | Section | Contents |
|---|---|---|
| `libhscl0` | libs | `libhscl.so.0*` (SONAME from `SOVERSION`), symbols file |
| `libhscl-dev` | libdevel | `hscl.h`, `libhscl.so`, `hscl.pc`, CMake config, `libhscl.3` |
| `hscl` | science | the command, `hscl.1`, selftest data |
| `python3-hscl` | python | the `hscl` module; Depends `libhscl0 (= ${binary:Version})`, `python3-numpy` |

No weights in any package (first-run fetch by `hscl fetch` or the first
command). Unlicense in `debian/copyright`, plus the Apache-2.0 notice for
the origin of the weights.

**Full Debian package construct** (same checklist as
`~/dev/delineate_opencl/TODO.md` Section 6): `control` with Homepage/Vcs,
`Rules-Requires-Root: no`, Multi-Arch; `rules` with `--with python3` and
tests under `nocheck`; a `.symbols` file for the library (after
`-fvisibility=hidden`); `.manpages` files; autopkgtest
(`debian/tests/control`: `--version`, `info --json`, `selftest`, Python
import); `lintian -I --pedantic` clean; install and removal test in a
clean trixie schroot or container.

*P11 - Done 20 Dec 2026 (packages built, lintian clean, tests verified
against staged packages; the root-requiring install test is handed over)*:

- `debian/` after the yolo/sam3 pattern: `libhscl0`, `libhscl-dev`,
  `hscl`, `python3-hscl` (+ dbgsym), native 3.0, `Rules-Requires-Root:
  no`, Multi-Arch same/foreign, Homepage/Vcs. Man pages ship through the
  `.install` files (dh_compress compresses them), as in yolo/sam3 - no
  separate `.manpages` files. The `hscl` package needs no selftest
  data: every selftest check is synthetic (the stale comment in
  `cli/hscl.c` said otherwise; fixed).
- symbols file: 65 `hscl_*` symbols at `@Base 0.1.0` +
  `Build-Depends-Package: libhscl-dev`; `DEBIAN/shlibs`
  (`libhscl 0 libhscl0 (>= 0.1.0)`) generated from it, so the `hscl`
  command gets `libhscl0 (>= 0.1.0)`.
- GRASS: the package builds the raster3d reader backend against Debian's
  `grass-dev` (8.4, `-DHSCL_GRASS_PREFIX=/usr/lib/grass84` from rules).
  Verified first that a reader linked against 8.4 opens the 8.6-era
  grid3d maps identically to the 8.6-linked build (`plumergat2lib_hyp4u1`
  with its `hyper.json`, `expeSiteAlpha_drone/mosaic_final`: same dims, georef,
  wavelengths) - the risk-9 failure was specific to the standalone
  `libras3d`.
- dpkg-shlibdeps cannot parse the GRASS SONAMEs (`libgrass_g3d.8.4.so`:
  version before `.so`, which `split_soname` rejects; `shlibs.local` is
  never reached), so it would silently drop the dependency. `rules`
  states it instead: `grass-core (>= 8.4.1)` via `dh_gencontrol
  -Vgrass:Depends`, version taken from the installed grass-core. The
  RUNPATH `/usr/lib/grass84/lib` (not on the system linker path; the
  grass-core binaries themselves carry the same) is kept, with a
  justified `custom-library-search-path` override per package.
- `lintian -I --pedantic ../hscl_0.1.0_amd64.changes`: clean.
- autopkgtest (`debian/tests/`: command `--version` + `info --json` +
  `selftest`, python-module, c-program, cmake-program; PoCL, no GPU
  needed): all four verified against a staged extraction of the built
  `.deb`s - `hscl selftest` 6/6 PASS on the Iris Xe (denoise and
  features really ran, weights present), the Python suite 16/16 with
  the staged library, the C and CMake programs link and run against the
  staged `-dev` files (the CMake config is relocatable).
- Install test and autopkgtest (done 20 Dec 2026, user-run with root):
  `sudo apt install` of the four packages succeeded; `autopkgtest . --
  null` then passed all four tests (command1 with the real `hscl
  selftest` 6/6 on the Iris Xe, python-module 16/16, c-program,
  cmake-program). The packages are installed system-wide on this
  machine; the removal check was not run (the install is kept). The
  four `.deb`s were also copied to the `debiantest` server
  (yann@10.42.0.89, Debian 13 trixie amd64), checksums verified, and
  installed there too; the weights were copied to the server as well
  and `hscl selftest` passes 6/6 on its AMD Polaris 10 GPU through
  rusticl - the kernels are validated on two vendors (Intel Iris Xe +
  AMD radeonsi).
  Packages live in `~/dev/` next to the yolo/sam3 ones.

### P12: Geovision integration (geovision TODO item 12)

Done on the geovision side, after `hscl` is packaged and installed by the
user. Nothing in this repository depends on geovision.

- Detection: geovision checks `hscl info --json` (version, device, weights
  present); if `hscl` is missing or its weights are absent, the geovision
  tools say so and name the package to install, and never fetch or build
  anything themselves.
- MCP tools: `hyper_features` (clusters and a similarity map on a cube,
  run as a background job with MetaMonitor progress), `hyper_probe`
  (fit against `cls_final` and report agreement per class),
  `hyper_denoise`.
- Comparison report on expeSiteAlpha: HyperSIGMA clusters / probe vs `cls_final`,
  with timings and the `upower` state.

*P12 - Done 20 Dec 2026 (geovision side; report in `doc/expeSiteAlpha_comparison.md`)*:

- `~/dev/MCP_geovision/src/geovision/hypersigma.py`: finds hscl via
  `GEOVISION_HSCL` or PATH, `hscl info --json` (cached), weights checked
  per command; missing tool/weights answer with the package name and
  `hscl fetch`, geovision never fetches or builds. Grass cubes go to hscl
  natively (`--grass-map/--grass-location/--grass-gisdbase`, no export);
  file cubes and labels through GDAL, labels cropped to the window through
  the world extent when both grids are known. Cache per cube+parameters
  (sha1 of fingerprint) under `~/.cache/geovision/hypersigma/`.
- Tools: `hyper_features` (features + clusters as a background job,
  `job=` polling, hscl reports its own MetaMonitor progress), `hyper_probe`
  (foreground, per-class agreement), `hyper_denoise`; registered in
  `models.py` (KNOWN_WEIGHTS "hypersigma") and `mcp_server.py`.
- hscl side fixes made for the integration: `--json` now emits a single
  JSON document (the five product-path printfs are guarded by `!g_json`);
  `probe --json` carries `per_class` (cls, n, correct, pred, agree), which
  the man page already promised; the man page documents the label-grid
  constraint. The installed 0.1.0 debs predate these: rebuild when the
  tree is committed.
- Tests: `FAKE_HSCL` + `test_hyper_features_probe_denoise_through_fake_hscl`
  and `test_hyper_background_job` in `tests/geovision_test.py` (44 pass).
- expeSiteAlpha comparison (Iris Xe, NEO, ac, 1280x896 window centred on the
  `cls_final` block, `window:400-1390`): probe ridge agreement 1.0000 on
  all 280 labelled tiles and per class (in-sample); k-means k=8/k=5
  dominant-class agreement 0.8500 (both dominant classes recovered at ~99/100 %,
  rare classes absorbed - unsupervised clustering is size-driven, the
  probe separates all six). Timings: features 103 s, cluster 63-67 s,
  probe 60 s (2.7-4.7 tiles/s end to end, peak RSS 10.7 GB). The dense-map
  accumulator (3 KB/px) is the memory wall: the full 3738x2691 labelled
  block would need ~31 GB, so the run stays within one window (~2 Mpx
  ceiling on 16 GB); details in `doc/expeSiteAlpha_comparison.md`.

### P13: Large and huge (optional)

Same graph, other widths; fp16 by default for huge; verify shapes from the
checkpoints; ask before downloading (4.1 + 4.0 GB, 8.0 + 8.0 GB).

### P14: Generic fine-tuned checkpoints (C, optional)

Load a `SSFusionFramework` (`ss_fusion_cls.py` / `ss_fusion_seg.py`)
checkpoint; PCA input path; per-pixel patch classification with batching.

## 6. Validation tolerances

Against the P0 golden dumps, fp32:

| Output | Tolerance |
|---|---|
| each kernel (unit test) | max abs error <= 1e-5 x max abs value |
| each encoder block | relative L2 <= 1e-4 |
| final encoder tokens | relative L2 <= 5e-4; cosine >= 0.9999 per token |
| `sample_attention` | relative L2 <= 1e-4 (bilinear edges included) |
| denoising output | PSNR difference vs reference <= 0.05 dB on the test tile |

fp16: final tokens cosine >= 0.999 per token; k-means assignments >= 99 %
identical to fp32 on the expeSiteAlpha test; denoising PSNR within 0.2 dB of fp32.

## 7. Open questions & risks

1. **Input scaling.** The Hyperion values divided by 4000 are not
   documented (L1R DN, radiance or reflectance). P0.5 measures it with the
   MAE decoder; until then, features on other data are of unknown quality.
   Decision (18 December 2026): P0.5 runs on expeSiteAlpha windows only, no Hyperion
   scene fetched, so the scaling answer rests on expeSiteAlpha alone; revisit if
   features look off on real Hyperion data later.
   *Resolved 18 Dec 2026 (P0.5, `doc/input_domain.md`)*: default
   `--scale reflectance` (stored/10000); radiance-scale inputs ruled out
   (16-35x worse reconstruction loss); risk downgraded to "revisit only if
   features look off on real Hyperion data".
2. **Domain gap.** Pretraining is spaceborne Hyperion at 30 m and about
   10 nm bands; expeSiteAlpha is a drone cube at 0.03 m with 408 bands. Spectral
   tokens should transfer better than spatial ones. Mitigations: `--gsd`
   block averaging, Hyperion-centre band resampling, and judging the result
   with the probe against `cls_final` (P12), not by eye.
3. **Spectral `pos_embed` shape**: settled in P0.2 — `[1,100,768]`, and the
   pretraining forward never adds it (2.3, `doc/checkpoints.md`).
4. **Denoising band grid.** The released models expect exactly 191 HYDICE
   bands. Resampling another sensor to that grid and back is lossy;
   document it and keep `--to-native` optional.
5. **Denoising graph not fully read** (adapters, `Spatial.py` forward):
   P0.3 before any C.
6. **Torch pickle reader** must stay a strict subset: unknown opcodes or
   compressed zip entries fail loudly, never guessed.
7. **Datasets.** HyperGlobal-450K and the WDC denoising data are on
   Hugging Face / Baidu; download only if the user asks (size first).
8. **Weights licence**: Apache-2.0 on the Hugging Face card; the code
   repository is Apache-2.0 too. Keep the NOTICE in the README and package.
 9. **GRASS 8.6 raster3d reading** (P3): the standalone `libras3d` 0.1.3
   package cannot open `grid3/<map>/{cellhd,cell}` maps written by GRASS
   8.6 (verified 18 Dec 2026: `Rast3d_open_cell_old` returns NULL even
   with `GISDBASE`/`LOCATION_NAME`/`MAPSET` set). The `hscl` cube reader
   must either link the raster3d library shipped with the GRASS that
   writes the maps, or shell out to `r3.what` (0.7 s per 64 x 64 x 408
   window — acceptable for tile-at-a-time use, not for streaming).

## 8. Effort, *estimate*

| Phase | Days |
|---|---|
| P0 reference, graph trace, input study | 1.5-2 |
| P1 pth reader, converter, download | 1-1.5 |
| P2 kernels | 1.5-2 |
| P3 preprocessing | 1-1.5 |
| P4-P5 encoders | 1 |
| P6-P7 products and heads | 1.5 |
| P8 denoising | 1.5-2 |
| P9 library API, CLI, Python module | 1.5-2 |
| P10-P11 performance, packaging (4 Debian packages) | 1-1.5 |
| P12 geovision integration | 0.5-1 |
| **Total (A + B)** | **12-16.5 working days** |
| P13, P14 (optional) | +1, +1.5 |
