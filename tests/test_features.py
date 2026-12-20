#!/usr/bin/env python3
"""P6 driver for src/features.c: the feature pipeline against numpy
references (TODO.md P6).

Synthetic deterministic cubes (no goldens needed):
  single tile   64x64, no nodata      - tokens bitwise equal to direct
                                        test_spat / test_spec runs on the
                                        same NCHW input; the dense map
                                        equals the bilinear (align_corners)
                                        upsample of the tokens; writers
                                        round-trip (.npy / JSON / GeoTIFF).
  multi tile    80x100, overlap 16,
                nodata block          - tile grid and windows, per-tile
                                        bitwise tokens (B = 6 direct run),
                                        raised-cosine blend reference,
                                        validity / nodata propagation,
                                        pooled + fused vectors, PCA
                                        (eigenvalues vs numpy, projection
                                        consistency, k capped at n - 1).
  spec only     64x64                 - no dense map, no fused, JSON
                                        shapes only list what exists.
  gsd wiring    64x64 -> 4 m          - block-mean downsampling reaches
                                        the products (32x32 dense, geotransform
                                        doubled, nodata blocks carried).

Profiles: the default (auto) one, then the forced cpu one (skipped when
the machine has no CPU OpenCL device). Skipped entirely when a
checkpoint or a test binary is absent.

Run:  tests/.venv/bin/python tests/test_features.py   (build/ must exist)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_features")
BIN_SPAT = os.path.join(BUILD, "test_spat")
BIN_SPEC = os.path.join(BUILD, "test_spec")
MODELS = os.environ.get("HSCL_MODELS",
                        os.path.join(os.path.expanduser("~"), "models",
                                     "hypersigma"))
SPAT_CKPT = os.path.join(MODELS, "spat-vit-base-ultra-checkpoint-1599.pth")
SPEC_CKPT = os.path.join(MODELS, "spec-vit-base-ultra-checkpoint-1599.pth")

BANDS = 100
DIM = 768
NT_SPAT = 64   # spatial tokens per tile
NT_SPEC = 100  # spectral tokens per tile
TILE = 64

fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
        print(f"FAIL: {what}")


def rel_l2(got, exp):
    e = np.linalg.norm(got - exp)
    n = np.linalg.norm(exp)
    return float(e / n) if n > 0 else float(e)


# ----------------------------------------------------------------------
# References mirroring the C code (prep.c tiling, kernels.cl upsample).

def reflect_idx(g, n):
    """prep.c reflect_idx: numpy-style mirror fold, period 2n."""
    if n <= 1:
        return 0
    if g < 0:
        g = -g
    period = 2 * n
    g = ((g % period) + period) % period
    if g >= n:
        g = period - 1 - g
    return g


def tile_ramp(t, pos, tile, overlap, edge):
    """prep.c tile_ramp: raised-cosine cross-fade of one tile axis."""
    if overlap <= 0:
        return 1.0
    if pos > 0 and t < overlap:
        return 0.5 * (1.0 - np.cos(np.pi * (t + 0.5) / overlap))
    if pos + tile - overlap < edge and t >= tile - overlap:
        return 0.5 * (1.0 + np.cos(np.pi * (t - (tile - overlap) + 0.5) /
                                   overlap))
    return 1.0


def bilinear_up(tokens):
    """The upsample_bilinear kernel (align_corners=True) as a numpy
    reference: tokens [64, 768] -> [64, 64, 768] float64. Token n sits
    at grid position (n // 8, n % 8)."""
    g = tokens.T.reshape(DIM, 8, 8).astype(np.float64)
    sy = np.arange(TILE, dtype=np.float64) * 7.0 / 63.0
    sx = np.arange(TILE, dtype=np.float64) * 7.0 / 63.0
    y0 = np.clip(np.floor(sy).astype(int), 0, 6)
    x0 = np.clip(np.floor(sx).astype(int), 0, 6)
    y1 = np.minimum(y0 + 1, 7)
    x1 = np.minimum(x0 + 1, 7)
    fy = sy - y0
    fx = sx - x0
    v00 = g[:, y0[:, None], x0[None, :]]
    v01 = g[:, y0[:, None], x1[None, :]]
    v10 = g[:, y1[:, None], x0[None, :]]
    v11 = g[:, y1[:, None], x1[None, :]]
    top = v00 + (v01 - v00) * fx[None, None, :]
    bot = v10 + (v11 - v10) * fx[None, None, :]
    out = top + (bot - top) * fy[None, :, None]
    return np.transpose(out, (1, 2, 0))


def tile_nchw(cube, x0, y0):
    """tiles_to_nchw for one tile: mirror-padded [64, 64, 100] HWC ->
    NCHW [1, 100, 64, 64] with NaN -> 0 (the encoder input)."""
    h, w = cube.shape[:2]
    t = np.empty((TILE, TILE, BANDS), dtype="<f4")
    for ly in range(TILE):
        sy = reflect_idx(y0 + ly, h)
        for lx in range(TILE):
            sx = reflect_idx(x0 + lx, w)
            t[ly, lx] = cube[sy, sx]
    return np.ascontiguousarray(np.nan_to_num(t).transpose(2, 0, 1))[None]


def make_cube(h, w, seed=0, nodata_box=None):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((h, w, BANDS)).astype("<f4")
    if nodata_box is not None:
        y0, y1, x0, x1 = nodata_box
        c[y0:y1, x0:x1, :] = np.nan
    return c


# ----------------------------------------------------------------------
# Binary runners.

def run_features(out, cube, extra, profile=None):
    """Run test_features on a cube; return the parsed meta dict or None."""
    os.makedirs(out, exist_ok=True)
    cb = os.path.join(out, "cube.bin")
    cube.astype("<f4").tofile(cb)
    h, w = cube.shape[:2]
    cmd = [BIN, "--run", SPAT_CKPT, SPEC_CKPT, str(h), str(w), cb, out]
    cmd += extra
    if profile:
        cmd += ["--profile", profile]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        check(False, f"features run {out}: "
              f"{r.stderr.strip() or r.stdout.strip()}")
        return None
    for line in r.stdout.splitlines():
        if line.startswith("meta "):
            f = line.split()[1:]
            return dict(H=int(f[0]), W=int(f[1]), bands=int(f[2]),
                        ntiles=int(f[3]), tile=int(f[4]), overlap=int(f[5]),
                        stride=int(f[6]), dense_dim=int(f[7]),
                        pca_k=int(f[8]), has_georef=int(f[9]),
                        north=float(f[10]), south=float(f[11]),
                        east=float(f[12]), west=float(f[13]),
                        ew_res=float(f[14]), ns_res=float(f[15]),
                        nodata=float(f[16]))
    check(False, f"features run {out}: no meta line")
    return None


def run_encoder(binary, ckpt, nchw, tmp, prefix, profile=None):
    """A direct test_spat / test_spec run; returns the tokens
    [B * ntiles, 768] float32 or None."""
    inp = os.path.join(tmp, f"{prefix}_enc_in.bin")
    nchw.astype("<f4").tofile(inp)
    cmd = [binary, "--run", ckpt, str(nchw.shape[0]), inp,
           os.path.join(tmp, prefix)]
    if profile:
        cmd += ["--profile", profile]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        check(False, f"direct encoder run {prefix}: "
              f"{r.stderr.strip() or r.stdout.strip()}")
        return None
    p = os.path.join(tmp, f"{prefix}.tokens.bin")
    if not os.path.exists(p):
        check(False, f"direct encoder run {prefix}: no tokens dump")
        return None
    return np.fromfile(p, dtype="<f4").reshape(-1, DIM)


def run_dump_tif(tif, prefix):
    """test_features --dump-tif: geometry, geotransform, nodata,
    metadata. Band data stays in PREFIX.bNNNN.bin files."""
    r = subprocess.run([BIN, "--dump-tif", tif, prefix],
                       capture_output=True, text=True)
    if r.returncode != 0:
        check(False, f"dump-tif {tif}: {r.stderr.strip() or r.stdout.strip()}")
        return None
    info = {"size": None, "gt": None, "nodata": {}, "source": "",
            "bandspec": ""}
    for line in r.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "size":
            info["size"] = tuple(int(x) for x in parts[1:4])
        elif parts[0] == "gt":
            info["gt"] = [float(x) for x in parts[1:7]]
        elif parts[0] == "nodata":
            info["nodata"][int(parts[1])] = float(parts[2])
        elif parts[0] == "source":
            info["source"] = line[len("source "):]
        elif parts[0] == "bandspec":
            info["bandspec"] = line[len("bandspec "):]
    return info


def load_dump(out, name, shape=None, dtype="<f4"):
    p = os.path.join(out, name)
    if not os.path.exists(p):
        return None
    a = np.fromfile(p, dtype=dtype)
    return a.reshape(shape) if shape else a


def tiles_grid(w, h, overlap):
    """The prep.c tile grid: x0/y0 = k * stride while < extent, tiles
    ordered row-major (ky outer, kx inner)."""
    stride = TILE - overlap
    ntx = (w + stride - 1) // stride
    nty = (h + stride - 1) // stride
    return [(kx * stride, ky * stride) for ky in range(nty)
            for kx in range(ntx)]


def dense_reference(cube, spat_tokens, grid, overlap):
    """The blend assembly as a float64 numpy reference: per tile the
    bilinear upsample of its tokens, scattered with the raised-cosine
    weights; nodata where no valid tile contributes."""
    h, w = cube.shape[:2]
    dense_sum = np.zeros((h, w, DIM))
    wsum = np.zeros((h, w))
    vsum = np.zeros((h, w))
    for t, (x0, y0) in enumerate(grid):
        up = bilinear_up(spat_tokens[t])
        for ly in range(TILE):
            y = y0 + ly
            if y < 0 or y >= h:
                continue
            sy = reflect_idx(y, h)
            for lx in range(TILE):
                x = x0 + lx
                if x < 0 or x >= w:
                    continue
                sx = reflect_idx(x, w)
                wgt = (tile_ramp(lx, x0, TILE, overlap, w) *
                       tile_ramp(ly, y0, TILE, overlap, h))
                v = 1.0 if np.isfinite(cube[sy, sx]).all() else 0.0
                dense_sum[y, x] += wgt * up[ly, lx]
                wsum[y, x] += wgt
                vsum[y, x] += wgt * v
    valid = (wsum > 0) & (vsum > 0)
    denom = np.where(wsum > 0, wsum, 1.0)[..., None]
    dense = np.where(valid[..., None], dense_sum / denom, np.nan)
    return dense, valid


def tile_valid_frac(cube, x0, y0):
    h, w = cube.shape[:2]
    cnt = 0
    for ly in range(TILE):
        for lx in range(TILE):
            if np.isfinite(cube[reflect_idx(y0 + ly, h),
                                reflect_idx(x0 + lx, w)]).all():
                cnt += 1
    return cnt / float(TILE * TILE)


def nan_equal(a, b):
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


# ----------------------------------------------------------------------
# Cases.

def check_writers(out, meta, dump_spat, dump_spec, dump_fused, dense,
                  label):
    """The .npy / JSON / GeoTIFF products of one run."""
    # .npy round-trips: shape + dtype + bits.
    if dump_spat is not None:
        a = np.load(os.path.join(out, "spat.npy"))
        check(a.shape == (meta["ntiles"], NT_SPAT, DIM),
              f"{label} spat.npy shape {a.shape}")
        check(a.dtype == np.dtype("<f4"), f"{label} spat.npy dtype {a.dtype}")
        check(nan_equal(a.reshape(-1), dump_spat),
              f"{label} spat.npy bits != dump")
    if dump_spec is not None:
        a = np.load(os.path.join(out, "spec.npy"))
        check(a.shape == (meta["ntiles"], NT_SPEC, DIM),
              f"{label} spec.npy shape {a.shape}")
        check(nan_equal(a.reshape(-1), dump_spec),
              f"{label} spec.npy bits != dump")
    if dump_fused is not None:
        a = np.load(os.path.join(out, "fused.npy"))
        check(a.shape == (meta["ntiles"], 2 * DIM),
              f"{label} fused.npy shape {a.shape}")
        check(nan_equal(a.reshape(-1), dump_fused),
              f"{label} fused.npy bits != dump")

    # JSON index.
    with open(os.path.join(out, "index.json")) as fp:
        j = json.load(fp)
    check(j["ntiles"] == meta["ntiles"], f"{label} json ntiles")
    check(j["width"] == meta["W"] and j["height"] == meta["H"],
          f"{label} json geometry")
    check(len(j["tiles"]) == meta["ntiles"], f"{label} json tiles list")
    check(j["georef"]["has_georef"] == meta["has_georef"],
          f"{label} json georef flag")
    if meta["has_georef"]:
        g = j["georef"]
        for key, val in [("north", meta["north"]), ("south", meta["south"]),
                         ("east", meta["east"]), ("west", meta["west"]),
                         ("ew_res", meta["ew_res"]), ("ns_res", meta["ns_res"])]:
            check(abs(g[key] - val) <= 1e-9 * max(1.0, abs(val)),
                  f"{label} json georef {key}")
        check(g["source"] == "test:synthetic", f"{label} json source")

    # GeoTIFF: only when the spatial encoder ran (dense map written).
    tif = os.path.join(out, "spat.tif")
    if dump_spat is not None and dense is not None:
        r = run_dump_tif(tif, os.path.join(out, "gt"))
        if r is None:
            return
        check(r["size"] == (meta["W"], meta["H"], dense.shape[-1]),
              f"{label} tif size {r['size']}")
        if meta["has_georef"]:
            gt_exp = [meta["west"], meta["ew_res"], 0.0, meta["north"], 0.0,
                      -meta["ns_res"]]
            check(all(abs(a - b) <= 1e-12 * max(1.0, abs(b))
                      for a, b in zip(r["gt"], gt_exp)),
                  f"{label} tif geotransform {r['gt']}")
        check(abs(r["nodata"].get(1, np.nan) - meta["nodata"]) <= 1e-6
              or (np.isnan(r["nodata"].get(1)) and np.isnan(meta["nodata"])),
              f"{label} tif nodata {r['nodata'].get(1)}")
        check(r["source"] == "test:synthetic", f"{label} tif source")
        # Band data: NaN -> sentinel, else exact float32 round-trip.
        for b in range(0, dense.shape[-1], max(1, dense.shape[-1] // 8)):
            band = np.fromfile(os.path.join(out, f"gt.b{b:04d}.bin"),
                               dtype="<f4").reshape(meta["H"], meta["W"])
            exp = dense[..., b]
            exp = np.where(np.isnan(exp), meta["nodata"], exp)
            check(nan_equal(band, exp), f"{label} tif band {b} data")
    else:
        check(not os.path.exists(tif), f"{label} tif must not exist")


def case_single(tmp, profile=None, tag=""):
    """One 64x64 tile, no nodata: bitwise encoder equality, the dense
    map against the bilinear reference, the writers."""
    label = f"single{tag}"
    cube = make_cube(64, 64, seed=1)
    out = os.path.join(tmp, f"{tag}single")
    meta = run_features(out, cube, ["--georef", "--nodata", "-9999"],
                        profile)
    if meta is None:
        return
    check((meta["H"], meta["W"]) == (64, 64), f"{label} geometry")
    check(meta["ntiles"] == 1, f"{label} ntiles {meta['ntiles']}")
    check(meta["overlap"] == 0 and meta["stride"] == TILE,
          f"{label} tiling")
    check(meta["dense_dim"] == DIM and meta["pca_k"] == 0,
          f"{label} dense dim / pca")
    check(meta["has_georef"] == 1 and meta["north"] == 1000.0 and
          meta["west"] == 2000.0 and meta["ew_res"] == 2.0 and
          meta["ns_res"] == 3.0, f"{label} georef meta")

    dump_spat = load_dump(out, "dump_spat.bin",
                          (meta["ntiles"], NT_SPAT, DIM))
    dump_spec = load_dump(out, "dump_spec.bin",
                          (meta["ntiles"], NT_SPEC, DIM))
    dump_fused = load_dump(out, "dump_fused.bin",
                           (meta["ntiles"], 2 * DIM))
    dense = load_dump(out, "dump_dense.bin",
                      (meta["H"], meta["W"], meta["dense_dim"]))
    valid = load_dump(out, "dump_valid.bin", dtype=np.uint8)
    tilevalid = load_dump(out, "dump_tilevalid.bin")
    if dump_spat is None or dump_spec is None or dense is None:
        check(False, f"{label} missing dumps")
        return

    # Bitwise: the pipeline tokens equal direct encoder runs on the same
    # NCHW input (the single tile IS the cube, no padding, no NaN).
    nchw = np.ascontiguousarray(cube.transpose(2, 0, 1))[None]
    st = run_encoder(BIN_SPAT, SPAT_CKPT, nchw, tmp, f"{tag}s1", profile)
    if st is not None:
        check(np.array_equal(st, dump_spat.reshape(-1, DIM)),
              f"{label} spat tokens bitwise vs direct run")
    st = run_encoder(BIN_SPEC, SPEC_CKPT, nchw, tmp, f"{tag}p1", profile)
    if st is not None:
        check(np.array_equal(st, dump_spec.reshape(-1, DIM)),
              f"{label} spec tokens bitwise vs direct run")

    # Dense map == bilinear upsample of the tokens (weight 1 everywhere,
    # no overlap): rel L2 <= 1e-5 (kernel float32 vs reference float64).
    exp = bilinear_up(dump_spat[0])
    rl = rel_l2(dense, exp)
    check(rl <= 1e-5, f"{label} dense vs bilinear: rel L2 {rl:.3e}")
    check(np.all(valid == 1), f"{label} dense all valid")
    check(np.all(tilevalid == 1.0), f"{label} tile_valid == 1")

    # Fused == concat(spat pooled, spec pooled), bitwise (memcpy).
    spat_pooled = load_dump(out, "dump_spatpooled.bin",
                            (meta["ntiles"], DIM))
    spec_pooled = load_dump(out, "dump_specpooled.bin",
                            (meta["ntiles"], DIM))
    if spat_pooled is not None and spec_pooled is not None:
        exp_fused = np.concatenate([spat_pooled, spec_pooled], axis=1)
        check(nan_equal(dump_fused, exp_fused),
              f"{label} fused == concat(pooled)")
        rl = rel_l2(spat_pooled, dump_spat.mean(axis=1))
        check(rl <= 1e-5, f"{label} spat pooled vs mean: {rl:.3e}")

    check_writers(out, meta, dump_spat, dump_spec, dump_fused, dense, label)

    # JSON: pca null, both encoders listed.
    with open(os.path.join(out, "index.json")) as fp:
        j = json.load(fp)
    check(j["pca"] is None, f"{label} json pca null")
    check(j["encoders"] == ["spat", "spec"], f"{label} json encoders")
    check(j["shapes"]["dense"] == [64, 64, DIM], f"{label} json dense shape")


def case_multi(tmp):
    """80x100 with overlap 16 and an interior nodata block: grid,
    bitwise tokens (B = 6), the blend reference, nodata, PCA."""
    cube = make_cube(80, 100, seed=2, nodata_box=(30, 40, 20, 30))
    overlap, batch = 16, 4
    out_a = os.path.join(tmp, "multi_a")
    meta = run_features(out_a, cube,
                        ["--georef", "--nodata", "-9999",
                         "--overlap", str(overlap), "--batch", str(batch)])
    if meta is None:
        return
    grid = tiles_grid(100, 80, overlap)
    check(meta["ntiles"] == len(grid), f"multi ntiles {meta['ntiles']}")
    check(meta["stride"] == TILE - overlap, f"multi stride")
    dump_grid = load_dump(out_a, "dump_grid.bin", dtype=np.int32)
    if dump_grid is not None:
        got = [(int(dump_grid[2 * i]), int(dump_grid[2 * i + 1]))
               for i in range(len(grid))]
        check(got == grid, f"multi tile grid {got} != {grid}")

    dump_spat = load_dump(out_a, "dump_spat.bin",
                          (meta["ntiles"], NT_SPAT, DIM))
    dump_spec = load_dump(out_a, "dump_spec.bin",
                          (meta["ntiles"], NT_SPEC, DIM))
    dump_fused = load_dump(out_a, "dump_fused.bin",
                           (meta["ntiles"], 2 * DIM))
    spat_pooled = load_dump(out_a, "dump_spatpooled.bin",
                            (meta["ntiles"], DIM))
    spec_pooled = load_dump(out_a, "dump_specpooled.bin",
                            (meta["ntiles"], DIM))
    dense = load_dump(out_a, "dump_dense.bin",
                      (meta["H"], meta["W"], meta["dense_dim"]))
    valid = load_dump(out_a, "dump_valid.bin", (meta["H"], meta["W"]),
                      dtype=np.uint8)
    tilevalid = load_dump(out_a, "dump_tilevalid.bin")
    if dump_spat is None or dense is None or valid is None:
        check(False, "multi missing dumps")
        return

    # Bitwise: all 6 tiles in one direct B = 6 run per encoder (the
    # batch fold is bitwise-invariant, P4/P5).
    batch_in = np.concatenate([tile_nchw(cube, x0, y0) for x0, y0 in grid],
                              axis=0)
    st = run_encoder(BIN_SPAT, SPAT_CKPT, batch_in, tmp, "m6", None)
    if st is not None:
        check(np.array_equal(st, dump_spat.reshape(-1, DIM)),
              "multi spat tokens bitwise vs direct B=6 run")
    st = run_encoder(BIN_SPEC, SPEC_CKPT, batch_in, tmp, "m6p", None)
    if st is not None:
        check(np.array_equal(st, dump_spec.reshape(-1, DIM)),
              "multi spec tokens bitwise vs direct B=6 run")

    # Blend reference: raised-cosine weights over the dumped tokens.
    exp_dense, exp_valid = dense_reference(cube, dump_spat, grid, overlap)
    check(np.array_equal(valid.astype(bool), exp_valid),
          "multi validity mask (nodata propagation)")
    m = exp_valid
    rl = rel_l2(dense[m], exp_dense[m])
    check(rl <= 1e-4, f"multi dense blend: rel L2 {rl:.3e}")
    # The interior nodata block is exactly the invalid region.
    box = np.zeros((80, 100), dtype=bool)
    box[30:40, 20:30] = True
    check(np.array_equal(~exp_valid, box), "multi invalid == nodata block")

    # Tile validity fractions.
    if tilevalid is not None:
        exp_tv = np.array([tile_valid_frac(cube, x0, y0)
                           for x0, y0 in grid])
        check(np.allclose(tilevalid, exp_tv, atol=1e-6),
              f"multi tile_valid {tilevalid} != {exp_tv}")

    # Pooled + fused.
    if spat_pooled is not None:
        rl = rel_l2(spat_pooled, dump_spat.mean(axis=1))
        check(rl <= 1e-5, f"multi spat pooled vs mean: {rl:.3e}")
    if dump_fused is not None and spat_pooled is not None:
        exp_fused = np.concatenate([spat_pooled, spec_pooled], axis=1)
        check(nan_equal(dump_fused, exp_fused), "multi fused == concat")

    check_writers(out_a, meta, dump_spat, dump_spec, dump_fused, dense,
                  "multi")

    # PCA run: k capped at ntiles - 1 = 5.
    out_b = os.path.join(tmp, "multi_b")
    meta_b = run_features(out_b, cube,
                          ["--georef", "--nodata", "-9999",
                           "--overlap", str(overlap), "--batch", str(batch),
                           "--pca", "8"])
    if meta_b is None:
        return
    k_exp = min(8, meta["ntiles"] - 1)
    check(meta_b["dense_dim"] == k_exp and meta_b["pca_k"] == k_exp,
          f"multi pca k {meta_b['pca_k']} (dense {meta_b['dense_dim']})")
    comp = load_dump(out_b, "dump_pca_comp.bin", (k_exp, DIM))
    mean = load_dump(out_b, "dump_pca_mean.bin")
    ev = load_dump(out_b, "dump_pca_ev.bin")
    proj = load_dump(out_b, "dump_dense.bin",
                     (meta_b["H"], meta_b["W"], k_exp))
    proj_valid = load_dump(out_b, "dump_valid.bin",
                           (meta_b["H"], meta_b["W"]), dtype=np.uint8)
    if comp is None or mean is None or ev is None or proj is None:
        check(False, "multi pca missing dumps")
        return

    # Eigenvalues vs numpy on the same float32 input.
    X = spat_pooled.astype(np.float64)
    n = X.shape[0]
    Xc = X - X.mean(axis=0)
    cov = Xc.T @ Xc / (n - 1)
    ev_ref = np.linalg.eigvalsh(cov)[::-1][:k_exp]
    check(np.all(np.abs(ev - ev_ref) <= 1e-5 * np.abs(ev_ref)),
          f"multi pca eigenvalues {ev} vs {ev_ref}")
    # Components orthonormal.
    gram = comp.astype(np.float64) @ comp.astype(np.float64).T
    check(np.allclose(gram, np.eye(k_exp), atol=1e-5),
          "multi pca components orthonormal")
    # Projection consistency: (dense768 - mean) @ comp^T, NaN re-masked.
    d768 = dense.astype(np.float64)
    pref = np.where(valid[..., None],
                    (np.nan_to_num(d768) - mean) @ comp.astype(np.float64).T,
                    np.nan)
    rl = rel_l2(proj[valid], pref[valid])
    check(rl <= 1e-4, f"multi pca projection: rel L2 {rl:.3e}")
    check(np.array_equal(proj_valid.astype(bool), valid.astype(bool)),
          "multi pca validity preserved")

    # JSON + GeoTIFF of the PCA run: 5 bands, k in the index.
    with open(os.path.join(out_b, "index.json")) as fp:
        j = json.load(fp)
    check(j["pca"] is not None and j["pca"]["k"] == k_exp,
          "multi json pca k")
    check(np.allclose(j["pca"]["eigenvalues"], ev, rtol=1e-6, atol=1e-9),
          "multi json eigenvalues")
    r = run_dump_tif(os.path.join(out_b, "spat.tif"),
                     os.path.join(tmp, "gtb"))
    if r is not None:
        check(r["size"] == (100, 80, k_exp), f"multi pca tif size {r['size']}")


def case_spec_only(tmp):
    """--no-spat: spectral tokens only, no dense map / fused products."""
    cube = make_cube(64, 64, seed=3)
    out = os.path.join(tmp, "spec_only")
    meta = run_features(out, cube, ["--no-spat"])
    if meta is None:
        return
    check(meta["dense_dim"] == 0, "spec-only dense_dim 0")
    check(not os.path.exists(os.path.join(out, "dump_dense.bin")),
          "spec-only no dense dump")
    check(not os.path.exists(os.path.join(out, "spat.npy")),
          "spec-only no spat.npy")
    check(not os.path.exists(os.path.join(out, "fused.npy")),
          "spec-only no fused.npy")
    check(not os.path.exists(os.path.join(out, "spat.tif")),
          "spec-only no spat.tif")
    dump_spec = load_dump(out, "dump_spec.bin", (meta["ntiles"], NT_SPEC, DIM))
    if dump_spec is None:
        check(False, "spec-only missing spec dump")
        return
    nchw = np.ascontiguousarray(cube.transpose(2, 0, 1))[None]
    st = run_encoder(BIN_SPEC, SPEC_CKPT, nchw, tmp, "so1", None)
    if st is not None:
        check(np.array_equal(st, dump_spec.reshape(-1, DIM)),
              "spec-only tokens bitwise vs direct run")
    with open(os.path.join(out, "index.json")) as fp:
        j = json.load(fp)
    check(j["encoders"] == ["spec"], f"spec-only json encoders {j['encoders']}")
    check("spat_tokens" not in j["shapes"] and "fused" not in j["shapes"]
          and "dense" not in j["shapes"], "spec-only json shapes")
    check("spec_tokens" in j["shapes"], "spec-only json spec_tokens")


def case_gsd(tmp):
    """--gsd wiring: 64x64 at 2 m -> 32x32 at 4 m, nodata blocks
    carried, geotransform doubled."""
    cube = make_cube(64, 64, seed=4, nodata_box=(14, 20, 10, 14))
    out = os.path.join(tmp, "gsd")
    meta = run_features(out, cube,
                        ["--georef", "--gsd", "4", "--nodata", "-9999"])
    if meta is None:
        return
    check((meta["H"], meta["W"]) == (32, 32), f"gsd geometry {meta['H']}x{meta['W']}")
    check(meta["ntiles"] == 1, f"gsd ntiles {meta['ntiles']}")
    check(abs(meta["ew_res"] - 4.0) < 1e-12 and abs(meta["ns_res"] - 6.0) < 1e-12,
          "gsd resolutions")
    check(abs(meta["south"] - (1000.0 - 32 * 6.0)) < 1e-9 and
          abs(meta["east"] - (2000.0 + 32 * 4.0)) < 1e-9, "gsd extent")
    dense = load_dump(out, "dump_dense.bin", (32, 32, DIM))
    valid = load_dump(out, "dump_valid.bin", (32, 32), dtype=np.uint8)
    if dense is None or valid is None:
        check(False, "gsd missing dumps")
        return
    # The 2x2 block means: a block is nodata when any source pixel is;
    # the box rows 14..19 / cols 10..13 -> blocks oy 7..9 / ox 5..6.
    exp_invalid = np.zeros((32, 32), dtype=bool)
    exp_invalid[7:10, 5:7] = True
    check(np.array_equal(~valid.astype(bool), exp_invalid),
          "gsd nodata blocks (any-source-NaN rule)")
    r = run_dump_tif(os.path.join(out, "spat.tif"), os.path.join(tmp, "gtg"))
    if r is not None:
        check(r["size"] == (32, 32, DIM), f"gsd tif size {r['size']}")
        gt_exp = [2000.0, 4.0, 0.0, 1000.0, 0.0, -6.0]
        check(all(abs(a - b) < 1e-12 for a, b in zip(r["gt"], gt_exp)),
              f"gsd tif geotransform {r['gt']}")


def main():
    for what, p in [("test_features", BIN), ("test_spat", BIN_SPAT),
                    ("test_spec", BIN_SPEC), ("spat ckpt", SPAT_CKPT),
                    ("spec ckpt", SPEC_CKPT)]:
        if not os.path.exists(p):
            print(f"SKIP: {what} missing: {p}", file=sys.stderr)
            return 0

    with tempfile.TemporaryDirectory(prefix="hscl_feat_") as tmp:
        case_single(tmp)
        case_multi(tmp)
        case_spec_only(tmp)
        case_gsd(tmp)
        # Forced cpu profile (PoCL): probe first with a real cube; a
        # machine without a CPU device fails with "no usable device",
        # a skip.
        os.makedirs(os.path.join(tmp, "probe"), exist_ok=True)
        np.random.default_rng(0).standard_normal(
            (64, 64, BANDS)).astype("<f4").tofile(
                os.path.join(tmp, "probe_cube.bin"))
        probe = subprocess.run(
            [BIN, "--run", SPAT_CKPT, SPEC_CKPT, "64", "64",
             os.path.join(tmp, "probe_cube.bin"), os.path.join(tmp, "probe"),
             "--profile", "cpu"],
            capture_output=True, text=True)
        if probe.returncode != 0:
            if "no usable device" in probe.stderr:
                print("  (no CPU OpenCL device: cpu profile skipped)")
            else:
                check(False, f"cpu probe: {probe.stderr.strip()}")
        else:
            case_single(tmp, profile="cpu", tag="cpu_")

    if fails:
        print(f"{len(fails)} check(s) failed")
        return 1
    print("test_features.py: all cross-checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())