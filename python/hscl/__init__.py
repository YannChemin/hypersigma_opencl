"""Python module for libhscl: HyperSIGMA hyperspectral foundation model
on OpenCL.

MODULE:     hscl
AUTHOR(S):  Yann Chemin
PURPOSE:    Call libhscl (package libhscl0) from Python through ctypes:
            open an OpenCL device, fetch and check the pinned WHU-Sigma
            HyperSIGMA checkpoints, load the frozen spatial / spectral
            MAE encoders and the released SSFusionFramework denoising
            models, run a hyperspectral cube (any GDAL raster, a GRASS
            raster3d or a numpy array) through the feature pipeline
            (tokens, dense maps, PCA) or the denoising pipeline, and
            analyse the features with the host heads (k-means, linear
            probes, change, similarity). Results come back as numpy
            views; no PyTorch is needed.

SPDX-License-Identifier: Unlicense

Example::

    import hscl

    with hscl.Context(profile="auto") as ctx:
        spat = hscl.Model(ctx, "spat")
        spec = hscl.Model(ctx, "spec")
        cube = hscl.Cube.read("scene.tif")
        f = hscl.features(spat, spec, cube.prepare(scale="minmax"))
        print(f.tensor("fused").shape)
        km = hscl.kmeans(f.tensor("fused"), k=8,
                         valid=f.tensor("tile_valid").astype("u1"))
        print(km.labels.shape, km.inertia)
"""

from __future__ import annotations

import ctypes
import os
from ctypes import byref, c_char_p, c_double, c_float, c_int, c_size_t, c_void_p

import numpy as np

from . import _lib
from ._lib import lib

__all__ = [
    "Context",
    "Cube",
    "Error",
    "Features",
    "KmeansResult",
    "Labels",
    "Model",
    "Prepared",
    "Probe",
    "abi_version",
    "change",
    "default_models_dir",
    "denoise",
    "features",
    "fetch",
    "kmeans",
    "labels_polygons",
    "labels_raster",
    "labels_to_tiles",
    "last_error",
    "list_devices",
    "read_npy",
    "similarity",
    "topk",
    "version",
    "weights_status",
    "write_geotiff",
    "write_npy",
]

PROFILES = ("auto", "cpu", "igpu", "dgpu", "egpu")
PRECISIONS = ("fp32", "fp16")
KINDS = ("spat", "spec", "denoise-gaussian", "denoise-complex", "fusion")
SCALES = ("none", "reflectance", "minmax")
PROBE_METHODS = ("ridge", "logistic", "knn")
LAYOUTS = ("hwc", "chw")
_VARIANTS = ("spat", "spec", "denoise-gaussian", "denoise-complex")
_WT_NAMES = {0: "missing", 1: "present", 2: "unconverted"}
_ERRLEN = 1024


class Error(RuntimeError):
    """A libhscl call failed; the message is the library's."""


def version() -> str:
    """Version of the loaded libhscl."""
    return lib.hscl_version().decode()


def abi_version() -> int:
    """Binary interface version of the loaded libhscl."""
    return lib.hscl_abi_version()


if abi_version() != _lib.ABI_VERSION:
    raise ImportError(
        f"libhscl ABI {abi_version()} does not match this module "
        f"(ABI {_lib.ABI_VERSION}): install matching libhscl0 and "
        "python3-hscl packages"
    )


def last_error() -> tuple[int, str]:
    """(code, message) of the last failed call on this thread."""
    return lib.hscl_errcode(), lib.hscl_errmsg().decode(errors="replace")


def _err() -> ctypes.Array:
    return ctypes.create_string_buffer(_ERRLEN)


def _fail(what: str, err: ctypes.Array) -> Error:
    return Error(f"{what}: {err.value.decode(errors='replace') or 'unknown error'}")


def _check(rc: int, what: str, err: ctypes.Array) -> None:
    if rc:
        raise _fail(what, err)


def _memstream(write) -> str:
    """Run write(FILE *) into an in-memory stream and return the text."""
    from ctypes import c_void_p as _vp

    buf, size = _vp(), c_size_t()
    f = _lib.libc.open_memstream(byref(buf), byref(size))
    if not f:
        raise Error("open_memstream failed")
    try:
        rc = write(f)
    finally:
        _lib.libc.fclose(f)
    try:
        text = ctypes.string_at(buf, size.value).decode() if buf.value else ""
    finally:
        _lib.libc.free(buf)
    if rc:
        raise Error(text.strip() or "write failed")
    return text


def list_devices() -> str:
    """The OpenCL platforms and devices with their capabilities."""
    return _memstream(lambda f: lib.hscl_list_devices(f))


def default_models_dir() -> str:
    """The models directory ($HSCL_MODELS, else ~/models/hypersigma)."""
    buf = ctypes.create_string_buffer(4096)
    err = _err()
    _check(lib.hscl_default_models_dir(buf, len(buf)), "models directory", err)
    return buf.value.decode()


def weights_status(variant: str) -> str:
    """State of one weight variant: "missing", "present" or
    "unconverted" (present but not at the pinned size)."""
    if variant not in _VARIANTS:
        raise ValueError(f"variant must be one of {', '.join(_VARIANTS)}")
    st, err = c_int(), _err()
    _check(lib.hscl_weights_status(variant.encode(), byref(st), err, _ERRLEN),
           f"weights status {variant}", err)
    return _WT_NAMES[st.value]


def fetch(variant: str = "all", progress=None) -> None:
    """Fetch one weight variant (or "all") into the default models
    directory: resumable, size- and sha256-checked.

    :param progress: callable(fraction, stage); the stage is the file
        name. Nothing is fetched silently: HSCL_OFFLINE=1 refuses with
        an Error unless the cache is already valid.
    """
    cb = (
        _lib.PROGRESS_FN(
            lambda _u, frac, stage: progress(frac, (stage or b"").decode())
        )
        if progress
        else ctypes.cast(None, _lib.PROGRESS_FN)
    )
    err = _err()
    _check(lib.hscl_fetch(variant.encode(), cb, None, err, _ERRLEN),
           f"fetch {variant}", err)


class Context:
    """An OpenCL device, shared by models.

    :param profile: "auto", "cpu", "igpu", "dgpu" or "egpu"
    :param precision: "fp32", or "fp16" tensor storage (needs
        cl_khr_fp16; the arithmetic stays float)
    :param metamonitor: MetaMonitor progress slots for the long runs
        (on by default, like the library)
    :param progress: callable(fraction, stage) for the long runs
    :param log: callable(level, message); the library prints nothing
        on its own
    """

    def __init__(
        self,
        profile: str = "auto",
        precision: str = "fp32",
        metamonitor: bool = True,
        progress=None,
        log=None,
    ):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
        o = _lib.CtxOptions()
        lib.hscl_ctx_options_default(byref(o))
        o.profile = PROFILES.index(profile)
        o.precision = PRECISIONS.index(precision)
        o.metamonitor = int(metamonitor)
        # The C callbacks must live as long as the context.
        self._progress = (
            _lib.PROGRESS_FN(
                lambda _u, frac, stage: progress(frac, (stage or b"").decode())
            )
            if progress
            else None
        )
        self._log = (
            _lib.LOG_FN(
                lambda _u, level, msg: log(level, (msg or b"").decode(errors="replace"))
            )
            if log
            else None
        )
        if self._progress:
            o.progress = self._progress
        if self._log:
            o.log = self._log
        err = _err()
        self._p = lib.hscl_ctx_create(byref(o), err, _ERRLEN)
        if not self._p:
            raise _fail("cannot open the OpenCL device", err)

    @property
    def device_name(self) -> str:
        return lib.hscl_ctx_device_name(self._p).decode()

    @property
    def platform_name(self) -> str:
        return lib.hscl_ctx_platform_name(self._p).decode()

    @property
    def profile(self) -> str:
        """The profile in use (the detected one when "auto" was asked)."""
        return lib.hscl_profile_name(lib.hscl_ctx_profile(self._p)).decode()

    @property
    def profile_reason(self) -> str:
        return lib.hscl_ctx_profile_reason(self._p).decode()

    def close(self) -> None:
        """Release the device; models loaded on it must be closed first."""
        if getattr(self, "_p", None):
            lib.hscl_ctx_destroy(self._p)
            self._p = None

    def __enter__(self) -> Context:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Model:
    """A HyperSIGMA checkpoint loaded on a context.

    :param ctx: the Context to run on (kept alive by the model)
    :param kind: "spat", "spec", "denoise-gaussian" or
        "denoise-complex" ("fusion" is P14, not supported yet)
    :param variant: "base" (the default; the pinned checkpoint), or
        None. "large" / "huge" are P13 and refused by the library
    :param checkpoint: explicit checkpoint file; None looks for the
        pinned file name in models_dir
    :param models_dir: models directory for the pinned file name
        (None: default_models_dir())
    """

    def __init__(
        self,
        ctx: Context,
        kind: str = "spat",
        variant: str | None = None,
        checkpoint: str | None = None,
        models_dir: str | None = None,
    ):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        self.ctx = ctx
        self._kind = KINDS.index(kind)
        o = _lib.ModelOptions()
        lib.hscl_model_options_default(byref(o))
        self._checkpoint = (
            os.fsencode(checkpoint) if checkpoint else None
        )
        self._models_dir = os.fsencode(models_dir) if models_dir else None
        if self._checkpoint:
            o.path = self._checkpoint
        if self._models_dir:
            o.models_dir = self._models_dir
        self._variant = variant.encode() if variant else None
        err = _err()
        self._p = lib.hscl_model_load(
            ctx._p, self._kind, self._variant, byref(o), err, _ERRLEN
        )
        if not self._p:
            raise _fail(f"cannot load the {kind} model", err)

    @property
    def kind(self) -> str:
        return KINDS[self._kind]

    @property
    def checkpoint(self) -> str:
        """The checkpoint path the model was loaded from."""
        return lib.hscl_model_checkpoint(self._p).decode()

    @property
    def info(self) -> dict:
        """{kind, width, depth, tokens, bands} of the loaded model."""
        info = _lib.ModelInfo()
        err = _err()
        _check(lib.hscl_model_info(self._p, byref(info)), "model info", err)
        return {
            "kind": info.kind.decode(),
            "width": info.width,
            "depth": info.depth,
            "tokens": info.tokens,
            "bands": info.bands,
        }

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.hscl_model_free(self._p)
            self._p = None

    def __enter__(self) -> Model:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _geo_dict(g) -> dict:
    """A hscl_geo_t (struct instance) as a dict."""
    return {
        "has_georef": bool(g.has_georef),
        "north": g.north,
        "south": g.south,
        "east": g.east,
        "west": g.west,
        "ew_res": g.ew_res,
        "ns_res": g.ns_res,
        "top": g.top,
        "bottom": g.bottom,
        "tb_res": g.tb_res,
        "proj": g.proj,
        "zone": g.zone,
    }


class Cube:
    """A hyperspectral cube in memory: [height][width][bands] float32,
    NaN = nodata.

    Build one with Cube.read() (a file or a GRASS raster3d) or
    Cube.from_array() (a numpy array). `.array` is a numpy view of the
    cube's buffer, kept alive by the cube: copy() it to keep the data
    past the cube's life.
    """

    def __init__(self, p, keep=None, borrowed=False):
        self._p = p
        self._keep = keep  # numpy buffers adopted without a copy
        # A borrowed cube (Prepared.cube) is freed with its owner:
        # closing it must not release the struct.
        self._borrowed = borrowed

    @classmethod
    def read(
        cls,
        path,
        grass_map: str | None = None,
        grass_location: str | None = None,
        grass_gisdbase: str | None = None,
        grass_gisbase: str | None = None,
        window: tuple[int, int, int, int] | None = None,
    ) -> Cube:
        """Read a cube: any GDAL raster (GeoTIFF, ENVI, ...), or a GRASS
        raster3d with the grass_* arguments (only one GRASS location per
        process). `window` is (x0, y0, w, h) in pixels from the
        north-west corner."""
        o = _lib.ReadOptions()
        lib.hscl_read_opts_default(byref(o))
        enc = lambda s: os.fsencode(s) if s else None
        o.grass_map = enc(grass_map)
        o.grass_location = enc(grass_location)
        o.grass_gisdbase = enc(grass_gisdbase)
        o.grass_gisbase = enc(grass_gisbase)
        if window:
            o.has_window = 1
            o.x0, o.y0, o.w, o.h = window
        p, err = ctypes.POINTER(_lib.Cube)(), _err()
        _check(
            lib.hscl_cube_read(os.fsencode(path), byref(o), byref(p), err, _ERRLEN),
            f"cannot read {path}",
            err,
        )
        return cls(p)

    @classmethod
    def from_array(
        cls,
        data: np.ndarray,
        layout: str = "hwc",
        wavelengths: np.ndarray | None = None,
        fwhm: np.ndarray | None = None,
    ) -> Cube:
        """Wrap a numpy array into a cube. `data` must be float32:
        "hwc" [rows][cols][bands] is adopted without a copy (the array
        must stay alive until the cube is closed; the cube keeps a
        reference), "chw" [bands][rows][cols] is transposed into a
        fresh copy. `wavelengths` / `fwhm` ([bands] float32) are
        copied. The cube carries no georeferencing."""
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")
        a = np.ascontiguousarray(data, dtype=np.float32)
        if a.ndim == 2:
            a = a[:, :, None]
        if a.ndim != 3:
            raise ValueError("data must be 3-D (rows, cols, bands) or (bands, rows, cols)")
        bands = a.shape[2] if layout == "hwc" else a.shape[0]
        rows, cols = (a.shape[0], a.shape[1]) if layout == "hwc" else (a.shape[1], a.shape[2])
        wl = (
            np.ascontiguousarray(wavelengths, dtype=np.float32)
            if wavelengths is not None
            else None
        )
        fw = np.ascontiguousarray(fwhm, dtype=np.float32) if fwhm is not None else None
        if wl is not None and wl.shape != (bands,):
            raise ValueError(f"wavelengths must be [{bands}]")
        if fw is not None and fw.shape != (bands,):
            raise ValueError(f"fwhm must be [{bands}]")
        p, err = ctypes.POINTER(_lib.Cube)(), _err()
        _check(
            lib.hscl_cube_from_array(
                a.ctypes.data_as(ctypes.POINTER(c_float)),
                bands,
                rows,
                cols,
                LAYOUTS.index(layout),
                wl.ctypes.data_as(ctypes.POINTER(c_float)) if wl is not None else None,
                fw.ctypes.data_as(ctypes.POINTER(c_float)) if fw is not None else None,
                byref(p),
                err,
                _ERRLEN,
            ),
            "cannot use the array",
            err,
        )
        # HWC is adopted (owned = 0): keep the buffer referenced.
        return cls(p, keep=None if p.contents.owned else a)

    @property
    def width(self) -> int:
        return self._p.contents.width

    @property
    def height(self) -> int:
        return self._p.contents.height

    @property
    def bands(self) -> int:
        return self._p.contents.bands

    @property
    def array(self) -> np.ndarray:
        """[height, width, bands] float32 view of the cube's buffer
        (no copy; valid until the cube is closed)."""
        c = self._p.contents
        return np.ctypeslib.as_array(c.data, (c.height, c.width, c.bands))

    @property
    def wavelengths(self) -> np.ndarray | None:
        """[bands] float32 view of the centre wavelengths, or None."""
        c = self._p.contents
        return (
            np.ctypeslib.as_array(c.wavelength_nm, (c.bands,)).copy()
            if c.wavelength_nm
            else None
        )

    @property
    def fwhm(self) -> np.ndarray | None:
        """[bands] float32 view of the FWHM values, or None."""
        c = self._p.contents
        return np.ctypeslib.as_array(c.fwhm_nm, (c.bands,)).copy() if c.fwhm_nm else None

    @property
    def geo(self) -> dict:
        g = _lib.Geo()
        err = _err()
        _check(lib.hscl_cube_geo(self._p, byref(g)), "cube geo", err)
        return _geo_dict(g)

    @property
    def source(self) -> str:
        return lib.hscl_cube_source(self._p).decode()

    def prepare(
        self,
        scale: str = "none",
        bands: str | None = None,
        gsd: float = 0.0,
    ) -> Prepared:
        """The documented preprocessing order gsd -> bands -> scale,
        as a deep copy (the cube is not modified).

        :param scale: "none", "reflectance" (stored / 10000) or
            "minmax" (the bounds are kept, so hscl.denoise() undoes
            the mapping)
        :param bands: band-grid spec ("window:<a>-<b>", "select:<n>",
            "hyperion[:<start>]", "hydice"; None keeps the bands)
        :param gsd: target pixel size in metres (0: keep)
        """
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {', '.join(SCALES)}")
        o = _lib.PrepOptions()
        lib.hscl_prep_options_default(byref(o))
        o.scale = SCALES.index(scale)
        self._bands = os.fsencode(bands) if bands else None
        o.bands = self._bands
        o.gsd = gsd
        p, err = c_void_p(), _err()
        _check(
            lib.hscl_prepare(self._p, byref(o), byref(p), err, _ERRLEN),
            "prepare failed",
            err,
        )
        return Prepared(p)

    def close(self) -> None:
        if getattr(self, "_p", None) and not self._borrowed:
            lib.hscl_cube_free(self._p)
        self._p = None
        self._keep = None

    def __enter__(self) -> Cube:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Prepared:
    """A prepared cube (the result of Cube.prepare()): a deep copy
    with the prep stages applied. `.cube` is the prepped cube's data
    as a numpy view; `.scale` / `.bounds` say what scaling ran."""

    def __init__(self, p: c_void_p):
        self._p = p

    @property
    def cube(self) -> Cube:
        """Borrowed cube view (valid until the Prepared is closed;
        closing it does not free the cube)."""
        return Cube(lib.hscl_prepared_cube(self._p), keep=self, borrowed=True)

    @property
    def scale(self) -> str:
        return SCALES[lib.hscl_prepared_scale(self._p, None, None)]

    @property
    def bounds(self) -> tuple[float, float] | None:
        """(vmin, vmax) in the input domain that a min-max scaling
        mapped onto [0, 1] (None for the other scales); hscl.denoise()
        undoes the mapping with them."""
        vmin, vmax = c_double(), c_double()
        scale = lib.hscl_prepared_scale(self._p, byref(vmin), byref(vmax))
        return (vmin.value, vmax.value) if scale == 2 else None

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.hscl_prepared_free(self._p)
            self._p = None

    def __enter__(self) -> Prepared:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Features:
    """The feature products of a prepared cube, run through the frozen
    encoders.

    Products (numpy views, valid until the Features is closed):
    "spat_tokens" [ntiles, 64, 768], "spec_tokens" [ntiles, 100, 768],
    "spat_pooled" / "spec_pooled" [ntiles, 768], "fused" [ntiles,
    1536], "tile_valid" [ntiles], "dense" [height, width, dense_dim],
    "pca_components" [pca_k, 768], "pca_mean" [768], "pca_ev" [pca_k]
    (None when the product does not exist). Scalars through .int():
    "ntiles", "tile", "overlap", "stride", "width", "height", "bands",
    "dim", "dense_dim", "pca_k".
    """

    def __init__(self, p: c_void_p, keep=None):
        self._p = p
        self._keep = keep

    def tensor(self, name: str) -> np.ndarray | None:
        """One product as a numpy view (None when it does not exist)."""
        t = lib.hscl_features_tensor(self._p, name.encode())
        if not t:
            return None
        c = t.contents
        shape = tuple(c.dims[i] for i in range(c.ndim))
        return np.ctypeslib.as_array(c.data, shape)

    def int(self, name: str) -> int:
        err = _err()
        v = lib.hscl_features_int(self._p, name.encode())
        if v < 0:
            raise _fail(f"no scalar {name}", err)
        return v

    @property
    def ntiles(self) -> int:
        return self.int("ntiles")

    @property
    def tile_x0(self) -> np.ndarray:
        """[ntiles] int32 view of the tile top-left corners."""
        return np.ctypeslib.as_array(
            lib.hscl_features_tile_x0(self._p), (self.ntiles,)
        )

    @property
    def tile_y0(self) -> np.ndarray:
        return np.ctypeslib.as_array(
            lib.hscl_features_tile_y0(self._p), (self.ntiles,)
        )

    @property
    def geo(self) -> dict:
        g = _lib.Geo()
        err = _err()
        _check(lib.hscl_features_geo(self._p, byref(g)), "features geo", err)
        return _geo_dict(g)

    @property
    def source(self) -> str:
        return lib.hscl_features_source(self._p).decode()

    def write_json(self, path) -> None:
        """The index JSON (tile windows, georeferencing, product
        shapes, provenance)."""
        err = _err()
        _check(lib.hscl_write_json(os.fsencode(path), self._p, err, _ERRLEN),
               f"cannot write {path}", err)

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.hscl_features_free(self._p)
            self._p = None

    def __enter__(self) -> Features:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _valid_bytes(valid):
    """A valid mask as the library's unsigned-char array, or None."""
    if valid is None:
        return None, None
    a = np.ascontiguousarray(valid, dtype=np.uint8)
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), a


def _rows(X: np.ndarray) -> tuple:
    """[n, dim] float32 contiguous + its ctypes pointer."""
    a = np.ascontiguousarray(X, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError("X must be 2-D [n, dim]")
    return a, a.ctypes.data_as(ctypes.POINTER(c_float))


def features(
    spat: Model | None,
    spec: Model | None,
    prepared: Prepared,
    overlap: int = 0,
    pca_k: int = 0,
    batch: int = 0,
) -> Features:
    """Run the frozen encoders over the tiles of a prepared cube.

    :param spat: the HSCL_SPAT model (None: spectral only)
    :param spec: the HSCL_SPEC model (None: spatial only)
    :param prepared: the cube to encode (Cube.prepare())
    :param overlap: tile overlap in pixels
    :param pca_k: PCA components (0: no PCA)
    :param batch: tiles per encoder batch (0: the default)
    """
    if spat is None and spec is None:
        raise ValueError("need at least one of spat / spec")
    o = _lib.FeaturesOptions()
    lib.hscl_features_options_default(byref(o))
    o.overlap = overlap
    o.pca_k = pca_k
    o.batch = batch
    p, err = c_void_p(), _err()
    _check(
        lib.hscl_features_run(
            spat._p if spat else None,
            spec._p if spec else None,
            prepared._p,
            byref(o),
            byref(p),
            err,
            _ERRLEN,
        ),
        "features failed",
        err,
    )
    return Features(p, keep=prepared)


def denoise(
    model: Model,
    prepared: Prepared,
    overlap: int = 0,
    tgt_wl: np.ndarray | None = None,
    tgt_fwhm: np.ndarray | None = None,
) -> Cube:
    """Denoise a prepared cube with an SSFusionFramework model
    ("denoise-gaussian" / "denoise-complex"). When the prep applied
    "minmax", the mapping is undone. `tgt_wl` / `tgt_fwhm` resample
    the output onto the target centre wavelengths (approximate)."""
    if model.kind not in ("denoise-gaussian", "denoise-complex"):
        raise ValueError("the model must be a denoising one")
    o = _lib.DenoiseOptions()
    lib.hscl_denoise_options_default(byref(o))
    o.overlap = overlap
    keep = []
    if tgt_wl is not None:
        wl = np.ascontiguousarray(tgt_wl, dtype=np.float32).ravel()
        o.tgt_wl = wl.ctypes.data_as(ctypes.POINTER(c_float))
        o.n_tgt = wl.shape[0]
        keep.append(wl)
    if tgt_fwhm is not None:
        fw = np.ascontiguousarray(tgt_fwhm, dtype=np.float32).ravel()
        o.tgt_fwhm = fw.ctypes.data_as(ctypes.POINTER(c_float))
        keep.append(fw)
    p, err = ctypes.POINTER(_lib.Cube)(), _err()
    _check(
        lib.hscl_denoise(model._p, prepared._p, byref(o), byref(p), err, _ERRLEN),
        "denoise failed",
        err,
    )
    return Cube(p, keep=keep or None)


class KmeansResult:
    """k-means on feature rows: `.labels` [n] int32 (-1 = invalid
    row) and `.centroids` [k, dim] (normalised rows when spherical),
    both numpy views kept alive by the result; `.iters`, `.inertia`,
    `.k`, `.dim`, `.n`."""

    def __init__(self, p, n: int):
        self._p = p
        self.n = n
        c = p.contents
        self.k, self.dim, self.iters, self.inertia = c.k, c.dim, c.iters, c.inertia
        self._n_view = n

    @property
    def labels(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._p.contents.labels, (self._n_view,))

    @property
    def centroids(self) -> np.ndarray:
        return np.ctypeslib.as_array(
            self._p.contents.centroids, (self.k, self.dim)
        )

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.hscl_kmeans_result_free(self._p)
            self._p = None

    def __enter__(self) -> KmeansResult:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def kmeans(
    X: np.ndarray,
    k: int,
    valid: np.ndarray | None = None,
    max_iter: int = 0,
    seed: int = 0,
    euclidean: bool = False,
) -> KmeansResult:
    """k-means on [n, dim] feature rows (deterministic: the
    k-means++ centres come from a seeded stream). `valid`: one byte
    per row (1 usable, 0 nodata). euclidean False: L2-normalise the
    rows first (the cosine geometry of ViT embeddings)."""
    a, xp = _rows(X)
    o = _lib.KmeansOptions()
    lib.hscl_kmeans_options_default(byref(o))
    o.k = k
    o.max_iter = max_iter
    o.seed = seed
    o.euclidean = int(euclidean)
    vp, vkeep = _valid_bytes(valid)
    p, err = ctypes.POINTER(_lib.KmeansResult)(), _err()
    _check(
        lib.hscl_kmeans(xp, a.shape[0], a.shape[1], vp, byref(o), byref(p),
                        err, _ERRLEN),
        "kmeans failed",
        err,
    )
    return KmeansResult(p, a.shape[0])


class Probe:
    """A linear probe on labelled feature rows: fit on [n, dim] rows
    with [n] class ids, predict the class of new rows.

    :param method: "ridge" (closed form), "logistic" (multinomial,
        L-BFGS) or "knn" (cosine top-k vote)
    :param lambda_: L2 penalty (ridge / logistic; 0: the default)
    :param k: k-NN neighbours (0: the default 5)
    :param weighted: k-NN distance-weighted vote
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        valid: np.ndarray | None = None,
        method: str = "ridge",
        lambda_: float = 0.0,
        max_iter: int = 0,
        tol: float = 0.0,
        k: int = 0,
        weighted: bool = False,
    ):
        if method not in PROBE_METHODS:
            raise ValueError(f"method must be one of {', '.join(PROBE_METHODS)}")
        a, xp = _rows(X)
        y = np.ascontiguousarray(y, dtype=np.int32).ravel()
        if y.shape[0] != a.shape[0]:
            raise ValueError("y must have one class per row")
        vp, vkeep = _valid_bytes(valid)
        o = _lib.ProbeOptions()
        lib.hscl_probe_options_default(byref(o))
        o.method = PROBE_METHODS.index(method)
        o.lambda_ = lambda_
        o.max_iter = max_iter
        o.tol = tol
        o.k = k
        o.weighted = int(weighted)
        self._p = c_void_p()
        err = _err()
        _check(
            lib.hscl_probe_fit(xp, a.shape[0], a.shape[1], vp,
                               y.ctypes.data_as(ctypes.POINTER(c_int)),
                               byref(o), byref(self._p), err, _ERRLEN),
            "probe fit failed",
            err,
        )
        self._keep = (a, y, vkeep)

    @property
    def nclass(self) -> int:
        """The number of classes the fit saw."""
        return lib.hscl_probe_nclass(self._p)

    def predict(self, X: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        """[n] int32 class ids (-1 on invalid rows)."""
        a, xp = _rows(X)
        vp, vkeep = _valid_bytes(valid)
        out = np.empty(a.shape[0], np.int32)
        err = _err()
        _check(
            lib.hscl_probe_predict(self._p, xp, a.shape[0], vp,
                                   out.ctypes.data_as(ctypes.POINTER(c_int)),
                                   err, _ERRLEN),
            "probe predict failed",
            err,
        )
        return out

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.hscl_probe_free(self._p)
            self._p = None

    def __enter__(self) -> Probe:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def change(
    A: np.ndarray, B: np.ndarray, valid: np.ndarray | None = None
) -> np.ndarray:
    """1 - cos(A_i, B_i) per row of two co-registered feature arrays
    ([n, dim] each); NaN where either row is invalid or zero-norm."""
    a, ap = _rows(A)
    b, bp = _rows(B)
    if b.shape != a.shape:
        raise ValueError("A and B must have the same shape")
    vp, vkeep = _valid_bytes(valid)
    out = np.empty(a.shape[0], np.float32)
    lib.hscl_change(ap, bp, a.shape[0], a.shape[1], vp,
                    out.ctypes.data_as(ctypes.POINTER(c_float)))
    return out


def similarity(
    query: np.ndarray, db: np.ndarray, valid: np.ndarray | None = None
) -> np.ndarray:
    """cos(query, DB_i) per row: query [dim] (or [nq, dim], then the
    result is [nq, n]), db [n, dim]; NaN where invalid."""
    q = np.ascontiguousarray(query, dtype=np.float32)
    d, dp = _rows(db)
    vp, vkeep = _valid_bytes(valid)
    out_ptr = ctypes.POINTER(c_float)
    if q.ndim == 1:
        if q.shape[0] != d.shape[1]:
            raise ValueError("query must be [dim]")
        sims = np.empty(d.shape[0], np.float32)
        lib.hscl_similarity(q.ctypes.data_as(out_ptr), q.shape[0], dp,
                            d.shape[0], vp,
                            sims.ctypes.data_as(out_ptr))
        return sims
    if q.ndim == 2:
        if q.shape[1] != d.shape[1]:
            raise ValueError("query must be [dim] or [nq, dim]")
        out = np.empty((q.shape[0], d.shape[0]), np.float32)
        for i in range(q.shape[0]):
            lib.hscl_similarity(
                q[i].ctypes.data_as(out_ptr), q.shape[1], dp, d.shape[0], vp,
                out[i].ctypes.data_as(out_ptr),
            )
        return out
    raise ValueError("query must be 1-D or 2-D")


def topk(sims: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k of a similarity row, descending (ties by smaller index);
    NaN rows are never returned. Returns (idx, val)."""
    s = np.ascontiguousarray(sims, dtype=np.float32).ravel()
    kk = min(k, s.shape[0])
    idx = np.empty(kk, np.int32)
    val = np.empty(kk, np.float32)
    n = lib.hscl_topk(s.ctypes.data_as(ctypes.POINTER(c_float)), s.shape[0], kk,
                      idx.ctypes.data_as(ctypes.POINTER(c_int)),
                      val.ctypes.data_as(ctypes.POINTER(c_float)))
    return idx[:n], val[:n]


class Labels:
    """Per-pixel class labels on a [width, height] grid: `.cls` is a
    numpy view [height, width] (row-major, y outer) of int32 class
    ids, -1 = unlabeled / nodata; `.nclass` the number of classes."""

    def __init__(self, p):
        self._p = p

    @property
    def width(self) -> int:
        return self._p.contents.width

    @property
    def height(self) -> int:
        return self._p.contents.height

    @property
    def nclass(self) -> int:
        return self._p.contents.nclass

    @property
    def cls(self) -> np.ndarray:
        c = self._p.contents
        return np.ctypeslib.as_array(c.cls, (c.height, c.width))

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.hscl_labels_free(self._p)
            self._p = None

    def __enter__(self) -> Labels:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def labels_raster(path, width: int = 0, height: int = 0) -> Labels:
    """A single-band label raster through GDAL (GeoTIFF, ENVI, any
    driver GDAL opens): NaN, negative and absurd values become -1.
    width / height: 0 = take the raster's, otherwise they must match
    it."""
    p, err = ctypes.POINTER(_lib.Labels)(), _err()
    _check(
        lib.hscl_labels_raster(os.fsencode(path), width, height, byref(p),
                               err, _ERRLEN),
        f"cannot read the labels {path}",
        err,
    )
    return Labels(p)


def labels_polygons(
    path,
    width: int,
    height: int,
    gt,
    field: str | None = None,
    class_arg: int = -1,
) -> Labels:
    """Polygon labels: every feature of an OGR-openable vector file
    rasterised onto the [width, height] grid with the north-up
    geotransform `gt` [6]. `field`: the attribute holding the integer
    class (None / "": the constant class_arg)."""
    gt = np.ascontiguousarray(gt, dtype=np.float64).ravel()
    if gt.shape[0] != 6:
        raise ValueError("gt must be [6]")
    p, err = ctypes.POINTER(_lib.Labels)(), _err()
    _check(
        lib.hscl_labels_polygons(
            os.fsencode(path), width, height,
            gt.ctypes.data_as(ctypes.POINTER(c_double)),
            field.encode() if field else None, class_arg, byref(p), err,
            _ERRLEN,
        ),
        f"cannot read the polygon labels {path}",
        err,
    )
    return Labels(p)


def labels_to_tiles(
    lab: Labels, ntiles: int, tile: int, tile_x0, tile_y0
) -> np.ndarray:
    """Per-tile majority class of a label raster over the tile windows
    [x0, y0, tile] (ties: smallest class; unlabelled tiles: -1)."""
    x0 = np.ascontiguousarray(tile_x0, dtype=np.int32).ravel()
    y0 = np.ascontiguousarray(tile_y0, dtype=np.int32).ravel()
    out = np.empty(ntiles, np.int32)
    err = _err()
    _check(
        lib.hscl_labels_to_tiles(lab._p, ntiles, tile,
                                 x0.ctypes.data_as(ctypes.POINTER(c_int)),
                                 y0.ctypes.data_as(ctypes.POINTER(c_int)),
                                 out.ctypes.data_as(ctypes.POINTER(c_int)),
                                 err, _ERRLEN),
        "labels to tiles failed",
        err,
    )
    return out


def write_npy(path, data: np.ndarray) -> None:
    """A float32 .npy file (C-order)."""
    a = np.ascontiguousarray(data, dtype=np.float32)
    dims = (c_int * a.ndim)(*a.shape)
    err = _err()
    _check(
        lib.hscl_write_npy(os.fsencode(path),
                           a.ctypes.data_as(ctypes.POINTER(c_float)),
                           a.ndim, dims, err, _ERRLEN),
        f"cannot write {path}",
        err,
    )


def read_npy(path) -> tuple[np.ndarray, tuple[int, ...]]:
    """Read a float32 .npy back: (array, dims). The array is a fresh
    copy (the library's buffer is freed before returning)."""
    data, ndim, dims = (ctypes.POINTER(c_float)(), c_int(),
                        ctypes.POINTER(c_int)())
    err = _err()
    _check(
        lib.hscl_read_npy(os.fsencode(path), byref(data), byref(ndim),
                          byref(dims), err, _ERRLEN),
        f"cannot read {path}",
        err,
    )
    try:
        shape = tuple(dims[i] for i in range(ndim.value))
        n = int(np.prod(shape)) if shape else 0
        arr = np.ctypeslib.as_array(data, (n,)).reshape(shape).copy()
        return arr, shape
    finally:
        _lib.libc.free(dims)
        _lib.libc.free(data)


def write_geotiff(
    path,
    data: np.ndarray,
    geo: dict | None = None,
    nodata: float | None = None,
    source: str | None = None,
    band_wl: np.ndarray | None = None,
) -> None:
    """A multi-band float32 GeoTIFF (one band per last array
    dimension; data [height, width, bands]). `geo`: the dict Cube.geo
    returns (None: band-index space, no projection)."""
    a = np.ascontiguousarray(data, dtype=np.float32)
    if a.ndim != 3:
        raise ValueError("data must be [height, width, bands]")
    height, width, bands = a.shape
    g = _lib.Geo()
    if geo:
        g.has_georef = int(geo.get("has_georef", True))
        for key in ("north", "south", "east", "west", "ew_res", "ns_res",
                    "top", "bottom", "tb_res"):
            setattr(g, key, geo.get(key, 0.0))
        g.proj, g.zone = geo.get("proj", 0), geo.get("zone", 0)
    wl = (
        np.ascontiguousarray(band_wl, dtype=np.float32).ravel()
        if band_wl is not None
        else None
    )
    if wl is not None and wl.shape[0] != bands:
        raise ValueError(f"band_wl must be [{bands}]")
    err = _err()
    _check(
        lib.hscl_write_geotiff(
            os.fsencode(path),
            a.ctypes.data_as(ctypes.POINTER(c_float)),
            width, height, bands,
            nodata if nodata is not None else float("nan"),
            byref(g) if geo else None,
            source.encode() if source else None,
            wl.ctypes.data_as(ctypes.POINTER(c_float)) if wl is not None else None,
            err,
            _ERRLEN,
        ),
        f"cannot write {path}",
        err,
    )