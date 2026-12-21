#!/usr/bin/env python3
"""P3 driver for src/reader.c (+ the reader->prep pipeline):

  - ENVI BSQ and GeoTIFF fixtures created by the C binary are read back
    through hscl_cube_read() and compared against numpy (values, NaN /
    nodata masks, wavelengths, georeferencing);
  - error cases: missing file, window outside the raster, missing GRASS
    map, window outside a GRASS map;
  - when the expeSiteAlpha location and the golden caches exist: the GRASS
    raster3d window read is compared bit-for-bit with the P0.4 golden
    window, and the read->bands->scale pipeline is compared with the
    expeSiteAlpha400 / win100 / win191 / denoise_in goldens (bit-exact).

Run:  tests/.venv/bin/python tests/test_reader.py   (build/ must exist)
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
BIN = os.path.join(BUILD, "test_reader")
PREP = os.path.join(BUILD, "test_prep")
GOLDEN = os.path.join(HERE, "golden")
expeSiteAlpha_LOC = os.path.expanduser("~/grassdata/expeSiteAlpha_drone")
expeSiteAlpha_MAP = "mosaic_final"
expeSiteAlpha_X0, expeSiteAlpha_Y0, expeSiteAlpha_WH = 4235, 5098, 64
CACHE = os.environ.get("HSCL_CACHE", os.path.expanduser("~/.cache/hscl"))
WINDOW_NPY = os.path.join(
    CACHE, f"expeSiteAlpha_{expeSiteAlpha_MAP}_x{expeSiteAlpha_X0}_y{expeSiteAlpha_Y0}_{expeSiteAlpha_WH}x{expeSiteAlpha_WH}.npy")

fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
        print(f"FAIL: {what}")


def gen(x, y, z):
    """The deterministic fixture cube (tests/test_reader.c:gen)."""
    if ((x * 3 + y * 5 + z * 11) % 23) == 0:
        return np.nan
    return float((x * 7 + y * 13 + z * 29) % 1000) / 250.0 - 2.0


def gen_cube(w, h, b):
    return np.array([[gen(x, y, z) for z in range(b)]
                     for y in range(h) for x in range(w)],
                    dtype=np.float32).reshape(h, w, b)


def run_dump(args):
    """Run test_reader with a dump mode; parse the text part and the
    raw float32 tail after the DATA marker."""
    r = subprocess.run([BIN] + args, capture_output=True)
    out = r.stdout
    marker = out.find(b"DATA\n")
    if marker < 0:
        # Failure: "code <rc>" on stdout, message on stderr.
        code = None
        for ln in out.decode().splitlines():
            if ln.startswith("code "):
                code = int(ln.split()[1])
        return {"code": code, "raw": None,
                "err": r.stderr.decode(errors="replace").strip()}
    text = out[:marker].decode()
    raw = np.frombuffer(out[marker + 5:], dtype="<f4")
    d = {"code": 0, "raw": raw, "err": r.stderr.decode(errors="replace")}
    wl, fw = [], []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("dims "):
            d["dims"] = tuple(int(v) for v in ln.split()[1:4])
        elif ln.startswith("georef "):
            p = ln.split()
            d["georef"] = int(p[1])
            d["north"], d["south"], d["east"], d["west"] = (
                float(p[2]), float(p[3]), float(p[4]), float(p[5]))
            d["ew_res"], d["ns_res"] = float(p[6]), float(p[7])
            d["proj"], d["zone"] = int(p[8]), int(p[9])
            d["top"], d["bottom"], d["tb_res"] = (
                float(p[10]), float(p[11]), float(p[12]))
        elif ln.startswith("wavelength "):
            n = int(ln.split()[1])
            wl = [float(x) for x in lines[i + 1:i + 1 + n]]
            i += n
        elif ln.startswith("fwhm "):
            n = int(ln.split()[1])
            fw = [float(x) for x in lines[i + 1:i + 1 + n]]
            i += n
        elif ln.startswith("source "):
            d["source"] = ln[len("source "):]
        i += 1
    d["wavelength_nm"] = np.array(wl, dtype=np.float32) if wl else None
    d["fwhm_nm"] = np.array(fw, dtype=np.float32) if fw else None
    w, h, b = d["dims"]
    check(raw.size == w * h * b, "raw size matches dims")
    return d


def cmp_cube(d, exp, what):
    """Compare a dumped cube with the expected [y][x][z] float32."""
    got = d["raw"].reshape(exp.shape)
    nan_got, nan_exp = np.isnan(got), np.isnan(exp)
    check(np.array_equal(nan_got, nan_exp), f"{what}: NaN mask")
    fin = ~nan_exp
    check(np.array_equal(got[fin], exp[fin]), f"{what}: finite values")


# --------------------------------------------------------------------------
# GDAL fixtures
# --------------------------------------------------------------------------

def test_envi(tmp):
    path = os.path.join(tmp, "scene.dat")
    w, h, b = 7, 5, 9
    r = subprocess.run([BIN, "--mk-envi", path, str(w), str(h), str(b)],
                       capture_output=True)
    check(r.returncode == 0, "mk-envi")
    d = run_dump(["--file", path])
    check(d["code"] == 0, f"envi read: {d.get('err')}")
    check(d["dims"] == (w, h, b), "envi dims")
    cmp_cube(d, gen_cube(w, h, b), "envi data")
    check(d["wavelength_nm"] is not None and
          np.allclose(d["wavelength_nm"], 400 + 10 * np.arange(b),
                      atol=1e-4),
          "envi wavelengths")
    check(d["fwhm_nm"] is not None and
          np.allclose(d["fwhm_nm"], 10.0, atol=1e-4),
          "envi fwhm")
    check(d["georef"] == 0, "envi no georef")
    check("ENVI" in d.get("source", ""), "envi source string")

    # Sub-window read.
    d = run_dump(["--file", path, "2", "1", "3", "2"])
    check(d["code"] == 0, "envi window read")
    full = gen_cube(w, h, b)
    cmp_cube(d, full[1:3, 2:5, :], "envi window data")


def test_gtiff(tmp):
    path = os.path.join(tmp, "scene.tif")
    w, h, b = 8, 6, 5
    r = subprocess.run([BIN, "--mk-gtiff", path, str(w), str(h), str(b)],
                       capture_output=True)
    check(r.returncode == 0, "mk-gtiff")
    d = run_dump(["--file", path])
    check(d["code"] == 0, f"gtiff read: {d.get('err')}")
    check(d["dims"] == (w, h, b), "gtiff dims")

    # Expected: gen(), with the nodata sentinel and the raw-NaN mask
    # both landing on NaN.
    exp = gen_cube(w, h, b)
    x = np.arange(w)[None, :, None]
    y = np.arange(h)[:, None, None]
    z = np.arange(b)[None, None, :]
    s = x + y + z
    exp[(s % 29) == 3] = np.nan
    exp[(s % 31) == 7] = np.nan
    cmp_cube(d, exp, "gtiff data")

    check(d["georef"] == 1, "gtiff georef")
    check(d["north"] == 4000000.0 and d["west"] == 500000.0,
          "gtiff origin")
    check(d["ew_res"] == 10.0 and d["ns_res"] == 10.0, "gtiff resolutions")
    check(d["east"] == 500000.0 + w * 10.0 and
          d["south"] == 4000000.0 - h * 10.0, "gtiff extent")
    check(d["top"] == b and d["bottom"] == 0 and d["tb_res"] == 1,
          "gtiff band axis")
    check(d["wavelength_nm"] is not None and
          np.allclose(d["wavelength_nm"], 400 + 10 * np.arange(b),
                      atol=1e-4),
          "gtiff wavelengths from metadata")
    check(d["fwhm_nm"] is None, "gtiff no fwhm")


def test_errors(tmp):
    d = run_dump(["--file", os.path.join(tmp, "nope.tif")])
    check(d["code"] == -1, f"missing file: code {d['code']}")

    path = os.path.join(tmp, "scene.tif")
    subprocess.run([BIN, "--mk-gtiff", path, "8", "6", "5"],
                   capture_output=True, check=True)
    d = run_dump(["--file", path, "6", "0", "4", "6"])
    check(d["code"] == -6, f"window outside: code {d['code']}")
    d = run_dump(["--file", path, "-1", "0", "4", "6"])
    check(d["code"] == -6, f"negative window: code {d['code']}")


# --------------------------------------------------------------------------
# GRASS raster3d
# --------------------------------------------------------------------------

def grass_available():
    """True when the binary has the raster3d backend compiled in."""
    d = run_dump(["--grass", "__probe__", "/nonexistent", "0", "0", "1", "1"])
    return d["code"] != -5  # -5 == HSCL_E_UNSUPPORTED


def test_grass(tmp):
    if not grass_available():
        print("SKIP: GRASS raster3d backend not compiled in")
        return
    if not os.path.isdir(expeSiteAlpha_LOC):
        print(f"SKIP: {expeSiteAlpha_LOC} not found")
        return

    # Missing map -> HSCL_E_NOTFOUND.
    d = run_dump(["--grass", "no_such_map@PERMANENT", expeSiteAlpha_LOC,
                  "0", "0", "8", "8"])
    check(d["code"] == -4, f"missing map: code {d['code']}")
    # Window beyond the raster -> HSCL_E_RANGE.
    d = run_dump(["--grass", expeSiteAlpha_MAP, expeSiteAlpha_LOC, "8460", "7270", "64", "64"])
    check(d["code"] == -6, f"map window outside: code {d['code']}")

    # The golden 64x64x408 window, bit-for-bit.
    if not os.path.exists(WINDOW_NPY):
        print(f"SKIP: golden window cache {WINDOW_NPY} missing")
        return
    golden = np.load(WINDOW_NPY)
    check(golden.shape == (expeSiteAlpha_WH, expeSiteAlpha_WH, 408), "golden window shape")
    d = run_dump(["--grass", expeSiteAlpha_MAP, expeSiteAlpha_LOC,
                  str(expeSiteAlpha_X0), str(expeSiteAlpha_Y0), str(expeSiteAlpha_WH), str(expeSiteAlpha_WH)])
    check(d["code"] == 0, f"grass read: {d.get('err')}")
    check(d["dims"] == (expeSiteAlpha_WH, expeSiteAlpha_WH, 408), "grass dims")
    cmp_cube(d, golden, "grass window")
    check(d["georef"] == 1, "grass georef")
    check(d["ew_res"] > 0 and d["ns_res"] > 0, "grass resolutions")

    # hyper.json metadata (inside the mapset directory).
    hyper = json.load(open(os.path.join(
        expeSiteAlpha_LOC, "PERMANENT", "grid3", expeSiteAlpha_MAP, "hyper.json")))
    wl = np.array(hyper["bands"]["wavelength"], dtype=np.float32)
    fw = np.array(hyper["bands"]["fwhm"], dtype=np.float32)
    check(d["wavelength_nm"] is not None and
          np.array_equal(d["wavelength_nm"], wl),
          "grass wavelengths == hyper.json")
    check(d["fwhm_nm"] is not None and np.array_equal(d["fwhm_nm"], fw),
          "grass fwhm == hyper.json")

    # ---- pipeline integration vs the P0.4 goldens ------------------------
    if not os.path.exists(PREP):
        print("SKIP: test_prep not built")
        return
    man = json.load(open(os.path.join(GOLDEN, "manifest.json")))

    def pipeline(bandspec, scale, expect_npy, transpose=True):
        out = os.path.join(tmp, "pipe.bin")
        r = subprocess.run(
            [PREP, "--pipeline", f"{expeSiteAlpha_MAP}@PERMANENT", expeSiteAlpha_LOC,
             str(expeSiteAlpha_X0), str(expeSiteAlpha_Y0), str(expeSiteAlpha_WH), str(expeSiteAlpha_WH),
             bandspec, scale, out],
            capture_output=True, text=True)
        check(r.returncode == 0, f"pipeline {bandspec} {scale}: "
              f"{r.stderr.strip()}")
        if r.returncode != 0 or not os.path.exists(out):
            return None
        w = h = expeSiteAlpha_WH
        b = int([ln for ln in r.stdout.splitlines()
                 if ln.startswith("dims ")][0].split()[3])
        arr = np.fromfile(out, dtype="<f4").reshape(h, w, b)
        exp = np.load(expect_npy)
        if transpose:
            # golden is NCHW with a leading batch axis [1, C, H, W]
            # -> [H, W, C].
            exp = exp.reshape(exp.shape[-3:]).transpose(1, 2, 0)
        check(arr.shape == exp.shape,
              f"pipeline {bandspec} shape {arr.shape} vs {exp.shape}")
        if arr.shape == exp.shape:
            check(np.array_equal(arr, exp, equal_nan=True),
                  f"pipeline {bandspec} {scale} bit-exact vs "
                  f"{os.path.basename(expect_npy)}")
        vmin = vmax = None
        for ln in r.stdout.splitlines():
            if ln.startswith("vmin "):
                vmin = float(ln.split()[1])
            if ln.startswith("vmax "):
                vmax = float(ln.split()[1])
        return vmin, vmax

    # denoise_in: the golden chain is select:191 -> reflectance ->
    # whole-window min-max (reference.py: vmin/vmax are float64 of the
    # float32-exact bounds of the reflectance-scaled window).
    res = pipeline("select:191", "reflectance+minmax",
                   os.path.join(GOLDEN, "denoise_in.npy"))
    if res and "denoise" in man:
        # %.17g round-trips the exact double of the float32 bound.
        check(res[0] == man["denoise"]["input_min"],
              "denoise vmin == manifest")
        check(res[1] == man["denoise"]["input_max"],
              "denoise vmax == manifest")
    # expeSiteAlpha400_input: window:400-1390 + reflectance (NCHW golden).
    pipeline("window:400-1390", "reflectance",
             os.path.join(GOLDEN, "expeSiteAlpha400_input.npy"))
    # expeSiteAlpha_win191 / win100: full-range selection + reflectance
    # (already [y][x][z] goldens).
    pipeline("select:191", "reflectance",
             os.path.join(GOLDEN, "expeSiteAlpha_win191.npy"), transpose=False)
    pipeline("select:100", "reflectance",
             os.path.join(GOLDEN, "expeSiteAlpha_win100.npy"), transpose=False)


def main():
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        test_envi(tmp)
        test_gtiff(tmp)
        test_errors(tmp)
        test_grass(tmp)
    if fails:
        print(f"{len(fails)} check(s) failed", file=sys.stderr)
        return 1
    print("test_reader.py: all cross-checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())