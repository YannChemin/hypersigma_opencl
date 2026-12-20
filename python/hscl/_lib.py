"""ctypes declarations of libhscl (include/hscl.h).

MODULE:     hscl._lib
AUTHOR(S):  Yann Chemin
PURPOSE:    Load libhscl.so.0 and declare the structures and functions of
            its public header, so that the Python module calls the library
            directly. The structures must match include/hscl.h field for
            field; ABI_VERSION must match HSCL_ABI_VERSION.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from ctypes import (
    CFUNCTYPE,
    POINTER,
    c_char,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_size_t,
    c_uint,
    c_void_p,
)

# The binary interface these declarations were written for.
ABI_VERSION = 1

PROGRESS_FN = CFUNCTYPE(None, c_void_p, c_double, c_char_p)
LOG_FN = CFUNCTYPE(None, c_void_p, c_int, c_char_p)

HSCL_MAX_DIMS = 8


class CtxOptions(ctypes.Structure):
    _fields_ = [
        ("profile", c_int),
        ("precision", c_int),
        ("progress", PROGRESS_FN),
        ("progress_user", c_void_p),
        ("log", LOG_FN),
        ("log_user", c_void_p),
        ("metamonitor", c_int),
    ]


class ModelOptions(ctypes.Structure):
    _fields_ = [("path", c_char_p), ("models_dir", c_char_p)]


class ModelInfo(ctypes.Structure):
    _fields_ = [
        ("kind", c_char_p),
        ("width", c_int),
        ("depth", c_int),
        ("tokens", c_int),
        ("bands", c_int),
    ]


class Geo(ctypes.Structure):
    _fields_ = [
        ("has_georef", c_int),
        ("north", c_double),
        ("south", c_double),
        ("east", c_double),
        ("west", c_double),
        ("ew_res", c_double),
        ("ns_res", c_double),
        ("top", c_double),
        ("bottom", c_double),
        ("tb_res", c_double),
        ("proj", c_int),
        ("zone", c_int),
    ]


class Cube(ctypes.Structure):
    _fields_ = [
        ("width", c_int),
        ("height", c_int),
        ("bands", c_int),
        ("owned", c_int),
        ("data", POINTER(c_float)),
        ("wavelength_nm", POINTER(c_float)),
        ("fwhm_nm", POINTER(c_float)),
        ("has_georef", c_int),
        ("north", c_double),
        ("south", c_double),
        ("east", c_double),
        ("west", c_double),
        ("ew_res", c_double),
        ("ns_res", c_double),
        ("top", c_double),
        ("bottom", c_double),
        ("tb_res", c_double),
        ("proj", c_int),
        ("zone", c_int),
        ("source", c_char * 256),
    ]


class ReadOptions(ctypes.Structure):
    _fields_ = [
        ("grass_map", c_char_p),
        ("grass_location", c_char_p),
        ("grass_gisdbase", c_char_p),
        ("grass_gisbase", c_char_p),
        ("has_window", c_int),
        ("x0", c_int),
        ("y0", c_int),
        ("w", c_int),
        ("h", c_int),
    ]


class PrepOptions(ctypes.Structure):
    _fields_ = [("scale", c_int), ("bands", c_char_p), ("gsd", c_double)]


class FeaturesOptions(ctypes.Structure):
    _fields_ = [
        ("encoders", c_int),
        ("tile", c_int),
        ("overlap", c_int),
        ("pca_k", c_int),
        ("batch", c_int),
    ]


class Tensor(ctypes.Structure):
    _fields_ = [
        ("ndim", c_int),
        ("dims", c_int * HSCL_MAX_DIMS),
        ("strides", ctypes.c_long * HSCL_MAX_DIMS),
        ("data", POINTER(c_float)),
    ]


class DenoiseOptions(ctypes.Structure):
    _fields_ = [
        ("overlap", c_int),
        ("tgt_wl", POINTER(c_float)),
        ("n_tgt", c_int),
        ("tgt_fwhm", POINTER(c_float)),
        ("approximate", c_int),
    ]


class KmeansOptions(ctypes.Structure):
    _fields_ = [
        ("k", c_int),
        ("max_iter", c_int),
        ("seed", c_uint),
        ("euclidean", c_int),
    ]


class KmeansResult(ctypes.Structure):
    _fields_ = [
        ("k", c_int),
        ("dim", c_int),
        ("iters", c_int),
        ("inertia", c_double),
        ("centroids", POINTER(c_float)),
        ("labels", POINTER(c_int)),
    ]


class ProbeOptions(ctypes.Structure):
    _fields_ = [
        ("method", c_int),
        ("lambda_", c_double),
        ("max_iter", c_int),
        ("tol", c_double),
        ("k", c_int),
        ("weighted", c_int),
    ]


class Labels(ctypes.Structure):
    _fields_ = [
        ("width", c_int),
        ("height", c_int),
        ("nclass", c_int),
        ("cls", POINTER(c_int)),
    ]


def _load() -> ctypes.CDLL:
    name = (
        os.environ.get("HSCL_LIBRARY")
        or ctypes.util.find_library("hscl")
        or "libhscl.so.0"
    )
    try:
        return ctypes.CDLL(name)
    except OSError as exc:
        raise ImportError(
            f"cannot load libhscl ({name}): install the libhscl0 package, "
            "or set HSCL_LIBRARY"
        ) from exc


lib = _load()
libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
libc.free.argtypes = [c_void_p]

_ERR = (c_char_p, c_size_t)
_SIGNATURES = {
    "hscl_version": (c_char_p, ()),
    "hscl_abi_version": (c_int, ()),
    "hscl_errmsg": (c_char_p, ()),
    "hscl_errcode": (c_int, ()),
    "hscl_ctx_options_default": (None, (POINTER(CtxOptions),)),
    "hscl_ctx_create": (c_void_p, (POINTER(CtxOptions), *_ERR)),
    "hscl_ctx_destroy": (None, (c_void_p,)),
    "hscl_ctx_device_name": (c_char_p, (c_void_p,)),
    "hscl_ctx_platform_name": (c_char_p, (c_void_p,)),
    "hscl_ctx_profile": (c_int, (c_void_p,)),
    "hscl_ctx_profile_reason": (c_char_p, (c_void_p,)),
    "hscl_profile_name": (c_char_p, (c_int,)),
    "hscl_profile_parse": (c_int, (c_char_p,)),
    "hscl_precision_parse": (c_int, (c_char_p,)),
    "hscl_list_devices": (c_int, (c_void_p,)),
    "hscl_default_models_dir": (c_int, (c_char_p, c_size_t)),
    "hscl_weights_status": (c_int, (c_char_p, POINTER(c_int), *_ERR)),
    "hscl_fetch": (c_int, (c_char_p, PROGRESS_FN, c_void_p, *_ERR)),
    "hscl_model_kind_name": (c_char_p, (c_int,)),
    "hscl_model_options_default": (None, (POINTER(ModelOptions),)),
    "hscl_model_load": (c_void_p, (c_void_p, c_int, c_char_p,
                                   POINTER(ModelOptions), *_ERR)),
    "hscl_model_free": (None, (c_void_p,)),
    "hscl_model_info": (c_int, (c_void_p, POINTER(ModelInfo))),
    "hscl_model_checkpoint": (c_char_p, (c_void_p,)),
    "hscl_read_opts_default": (None, (POINTER(ReadOptions),)),
    "hscl_cube_read": (c_int, (c_char_p, POINTER(ReadOptions),
                               POINTER(POINTER(Cube)), *_ERR)),
    "hscl_cube_from_array": (c_int, (POINTER(c_float), c_int, c_int, c_int,
                                     c_int, POINTER(c_float), POINTER(c_float),
                                     POINTER(POINTER(Cube)), *_ERR)),
    "hscl_cube_free": (None, (POINTER(Cube),)),
    "hscl_cube_geo": (c_int, (POINTER(Cube), POINTER(Geo))),
    "hscl_cube_source": (c_char_p, (POINTER(Cube),)),
    "hscl_prep_options_default": (None, (POINTER(PrepOptions),)),
    "hscl_prepare": (c_int, (POINTER(Cube), POINTER(PrepOptions),
                             POINTER(c_void_p), *_ERR)),
    "hscl_prepared_free": (None, (c_void_p,)),
    "hscl_prepared_cube": (POINTER(Cube), (c_void_p,)),
    "hscl_prepared_scale": (c_int, (c_void_p, POINTER(c_double),
                                    POINTER(c_double))),
    "hscl_features_options_default": (None, (POINTER(FeaturesOptions),)),
    "hscl_features_run": (c_int, (c_void_p, c_void_p, c_void_p,
                                  POINTER(FeaturesOptions),
                                  POINTER(c_void_p), *_ERR)),
    "hscl_features_free": (None, (c_void_p,)),
    "hscl_features_tensor": (POINTER(Tensor), (c_void_p, c_char_p)),
    "hscl_features_int": (c_int, (c_void_p, c_char_p)),
    "hscl_features_tile_x0": (POINTER(c_int), (c_void_p,)),
    "hscl_features_tile_y0": (POINTER(c_int), (c_void_p,)),
    "hscl_features_geo": (c_int, (c_void_p, POINTER(Geo))),
    "hscl_features_source": (c_char_p, (c_void_p,)),
    "hscl_denoise_options_default": (None, (POINTER(DenoiseOptions),)),
    "hscl_denoise": (c_int, (c_void_p, c_void_p, POINTER(DenoiseOptions),
                             POINTER(POINTER(Cube)), *_ERR)),
    "hscl_kmeans_options_default": (None, (POINTER(KmeansOptions),)),
    "hscl_kmeans": (c_int, (POINTER(c_float), c_int, c_int,
                            POINTER(ctypes.c_ubyte), POINTER(KmeansOptions),
                            POINTER(POINTER(KmeansResult)), *_ERR)),
    "hscl_kmeans_result_free": (None, (POINTER(KmeansResult),)),
    "hscl_probe_options_default": (None, (POINTER(ProbeOptions),)),
    "hscl_probe_fit": (c_int, (POINTER(c_float), c_int, c_int,
                               POINTER(ctypes.c_ubyte), POINTER(c_int),
                               POINTER(ProbeOptions), POINTER(c_void_p),
                               *_ERR)),
    "hscl_probe_predict": (c_int, (c_void_p, POINTER(c_float), c_int,
                                   POINTER(ctypes.c_ubyte), POINTER(c_int),
                                   *_ERR)),
    "hscl_probe_nclass": (c_int, (c_void_p,)),
    "hscl_probe_free": (None, (c_void_p,)),
    "hscl_change": (None, (POINTER(c_float), POINTER(c_float), c_int, c_int,
                           POINTER(ctypes.c_ubyte), POINTER(c_float))),
    "hscl_similarity": (None, (POINTER(c_float), c_int, POINTER(c_float),
                               c_int, POINTER(ctypes.c_ubyte),
                               POINTER(c_float))),
    "hscl_topk": (c_int, (POINTER(c_float), c_int, c_int, POINTER(c_int),
                          POINTER(c_float))),
    "hscl_labels_free": (None, (POINTER(Labels),)),
    "hscl_labels_raster": (c_int, (c_char_p, c_int, c_int,
                                   POINTER(POINTER(Labels)), *_ERR)),
    "hscl_labels_polygons": (c_int, (c_char_p, c_int, c_int,
                                     POINTER(c_double), c_char_p, c_int,
                                     POINTER(POINTER(Labels)), *_ERR)),
    "hscl_labels_to_tiles": (c_int, (POINTER(Labels), c_int, c_int,
                                     POINTER(c_int), POINTER(c_int),
                                     POINTER(c_int), *_ERR)),
    "hscl_write_npy": (c_int, (c_char_p, POINTER(c_float), c_int,
                               POINTER(c_int), *_ERR)),
    "hscl_read_npy": (c_int, (c_char_p, POINTER(POINTER(c_float)),
                              POINTER(c_int), POINTER(POINTER(c_int)),
                              *_ERR)),
    "hscl_write_geotiff": (c_int, (c_char_p, POINTER(c_float), c_int, c_int,
                                   c_int, c_float, POINTER(Geo), c_char_p,
                                   POINTER(c_float), *_ERR)),
    "hscl_write_json": (c_int, (c_char_p, c_void_p, *_ERR)),
}
for _name, (_res, _args) in _SIGNATURES.items():
    _f = getattr(lib, _name)
    _f.restype = _res
    _f.argtypes = list(_args)

libc.open_memstream.restype = c_void_p
libc.open_memstream.argtypes = [POINTER(c_void_p), POINTER(c_size_t)]
libc.fclose.argtypes = [c_void_p]