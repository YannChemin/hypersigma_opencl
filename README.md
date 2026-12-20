# hscl: HyperSIGMA inference with OpenCL

`libhscl` runs [HyperSIGMA](https://whu-sigma.github.io/HyperSIGMA/), the
hyperspectral foundation model of WHU-Sigma, on any OpenCL 1.2 device —
integrated GPUs (Intel NEO, Mesa rusticl), discrete and external GPUs, and
CPUs through PoCL — with **no PyTorch, CUDA, OpenMMLab or Python at run
time**. The `hscl` command and the Python module `hscl` are thin layers
over the shared library `libhscl.so.0`.

**Status: work in progress.** The frozen encoders (feature extraction),
the two released denoising models, the host heads and the interfaces
(C API, CLI, Python module) are done; performance work and packaging are
next. The work plan, the model specification read from the upstream
sources and the validation tolerances are in [TODO.md](TODO.md).

## What it does

- `hscl features`: per-tile spatial (8 x 8 x 768) and spectral (100 x 768)
  tokens of a hyperspectral cube, as `.npy` or as dense rasters (GeoTIFF,
  GRASS raster3d), with optional on-device PCA to k components;
- `hscl cluster`, `hscl probe`, `hscl change`, `hscl search`: host-side
  heads (k-means, linear probe, cosine change and similarity maps) fitted
  on those embeddings;
- `hscl denoise`: the two released fine-tuned denoising models (Gaussian
  and complex noise, 191-band HYDICE tiles);
- `hscl info`, `hscl fetch`, `hscl selftest`.

Weights are fetched on first run into `$HOME/models/hypersigma/` (override
with `HSCL_MODELS`); apart from that fetch `hscl` never touches the
network.

## Build

```sh
cmake -B build && cmake --build build -j
cmake --install build   # optional; pkg-config hscl, find_package(hscl)
```

Needs CMake, a C11 compiler, OpenCL, GDAL; GRASS 8.6 headers for the
raster3d reader (`HSCL_GRASS_PREFIX`).

## Command line

```sh
hscl fetch spat spec          # the pinned checkpoints, once
hscl features scene.tif --pca 32 --json
hscl denoise hydice.tif clean.tif --bands hydice
hscl cluster scene.tif --k 8
```

`hscl info` reports the device, the profile in use and the weights;
`man hscl` documents every subcommand.

## C

```c
#include <hscl.h>

hscl_ctx_options_t co;
hscl_ctx_options_default(&co);            /* auto profile, fp32 */
hscl_ctx *ctx = hscl_ctx_create(&co, err, sizeof err);
hscl_model_options_t mo;
hscl_model_options_default(&mo);          /* the pinned checkpoints */
hscl_model *spat = hscl_model_load(ctx, HSCL_SPAT, NULL, &mo, err, sizeof err);
hscl_model *spec = hscl_model_load(ctx, HSCL_SPEC, NULL, &mo, err, sizeof err);

hscl_cube_t *cube;
hscl_read_opts ro;
hscl_read_opts_default(&ro);
hscl_cube_read("scene.tif", &ro, &cube, err, sizeof err);
hscl_prep_options_t po;
hscl_prep_options_default(&po);
hscl_prepared *prep;
hscl_prepare(cube, &po, &prep, err, sizeof err);
hscl_cube_free(cube);

hscl_features_options_t fo;
hscl_features_options_default(&fo);
hscl_features *f;
hscl_features_run(spat, spec, prep, &fo, &f, err, sizeof err);
const hscl_tensor_t *t = hscl_features_tensor(f, "fused");  /* [ntiles, 1536] */
```

Every failing call returns a negative `HSCL_E*` code with the message in
`err` (and in the thread-local `hscl_errmsg()`); the library prints
nothing and never calls `exit()`. Link with
`pkg-config --cflags --libs hscl` or `find_package(hscl)` +
`hscl::hscl`; `man libhscl` documents the whole API.

## Python

```python
import hscl

with hscl.Context(profile="auto") as ctx:
    spat = hscl.Model(ctx, "spat")
    spec = hscl.Model(ctx, "spec")
    with hscl.Cube.read("scene.tif") as cube:
        with cube.prepare(scale="minmax") as prep:
            f = hscl.features(spat, spec, prep)
            fused = f.tensor("fused")     # [ntiles, 1536] numpy view
            km = hscl.kmeans(fused, k=8)
            print(km.labels.shape, km.inertia)
```

The module loads `libhscl.so.0` through ctypes (`HSCL_LIBRARY` to point
it elsewhere, `find_library("hscl")` otherwise) and checks the ABI at
import. Results come back as numpy views kept alive by their owner; no
PyTorch. Package `python3-hscl` (in-tree: `pip install python/`).

## Credits and licence

- **Model code and weights**: HyperSIGMA (Wuhan University, WHU-Sigma),
  Apache-2.0. Paper: *HyperSIGMA: Hyperspectral Intelligence Comprehension
  Foundation Model*, IEEE TPAMI 2025, [arXiv:2406.11519](https://arxiv.org/abs/2406.11519).
  Weights: [WHU-Sigma/HyperSIGMA](https://huggingface.co/WHU-Sigma/HyperSIGMA),
  apache-2.0.
- **This code**: Unlicense, see [LICENSE](LICENSE).