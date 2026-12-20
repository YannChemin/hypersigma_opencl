# hscl (Python)

Python module for libhscl: the HyperSIGMA hyperspectral foundation model
(WHU-Sigma) on any OpenCL device, without PyTorch. It loads `libhscl.so.0`
(package `libhscl0`) through ctypes and reads the pinned WHU-Sigma
checkpoints from `~/models/hypersigma/` (`$HSCL_MODELS` to override).

```python
import hscl

with hscl.Context(profile="auto") as ctx:
    spat = hscl.Model(ctx, "spat")
    spec = hscl.Model(ctx, "spec")
    with hscl.Cube.read("scene.tif") as cube:
        with cube.prepare(scale="minmax") as prep:
            f = hscl.features(spat, spec, prep)
            fused = f.tensor("fused")  # [ntiles, 1536] numpy view
            km = hscl.kmeans(fused, k=8,
                             valid=f.tensor("tile_valid").astype("u1"))
            print(km.labels.shape, km.inertia)
```

`Cube.read()` opens any GDAL raster (GeoTIFF, ENVI, ...) or a GRASS
raster3d; `Cube.from_array()` wraps a numpy array. The feature products
(spatial / spectral / fused tokens, dense maps, PCA) and the denoising
cubes come back as numpy views kept alive by their owner. The host heads
(`kmeans`, `Probe`, `change`, `similarity`, `topk`) and the label readers
(`labels_raster`, `labels_polygons`) run on the CPU.

The checkpoints are never downloaded unless asked (`hscl.fetch()`, or the
`hscl fetch` CLI; offline runs refuse with `HSCL_OFFLINE=1` unless the
cache is valid).

Environment: `HSCL_LIBRARY` (library path), `HSCL_MODELS` (models
directory), `HSCL_OFFLINE=1` (refuse any download).