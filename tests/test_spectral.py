#!/usr/bin/env python3
"""P3 driver for src/spectral.c: numpy cross-checks of the emit modes.

  - --emit-window: the golden P0.5 selection rule (inclusive window,
    evenly spaced indices, np.round half-to-even) on synthetic grids
    and on the real expeSiteAlpha wavelength table (when the location exists);
  - --emit-hyperion: the embedded calibrated-B8..B126 grid anchors;
  - --emit-resample: the Gaussian overlap-integral matrix (and the
    delta-source fallback) against an analytic numpy reference.

Run:  tests/.venv/bin/python tests/test_spectral.py   (build/ must exist)
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_spectral")
expeSiteAlpha_LOC = os.path.expanduser("~/grassdata/expeSiteAlpha_drone/PERMANENT")
expeSiteAlpha_HYPER = os.path.join(expeSiteAlpha_LOC, "grid3", "mosaic_final", "hyper.json")

fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
        print(f"FAIL: {what}")


def run(args, inp=None):
    r = subprocess.run([BIN] + args, capture_output=True, text=True,
                       input=inp)
    return r.stdout.splitlines(), r.stderr


def wl_file(path, values):
    with open(path, "w") as f:
        for v in values:
            # float(v): numpy 2.x repr() of np.float64 wraps the value.
            f.write(f"{float(v)!r}\n")


def test_window(tmp):
    # Synthetic grids: a clean step-5 one, an awkward linspace and a
    # fine one. The C side casts the (double) wavelengths to float32
    # before the inclusive comparison, so do the same here.
    for wl, first, last, nout in [
        (np.arange(400, 1400, 5.0), 400, 1390, 100),
        (np.linspace(380, 2500, 242), 400, 1400, 100),
        (np.arange(350, 2500, 10.0), 355, 2495, 191),
        (np.arange(400, 500, 1.0), 420, 480, 7),
    ]:
        p = os.path.join(tmp, "wl.txt")
        wl_file(p, wl)
        out, err = run(["--emit-window", p, str(first), str(last),
                        str(nout)])
        check(out and out[0] == "code 0", f"window rc {wl[0]}..{wl[-1]}")
        idx = np.array([int(x) for x in out[1:]])
        wl32 = wl.astype(np.float32)
        sel = np.where((wl32 >= first) & (wl32 <= last))[0]
        exp = np.round(np.linspace(sel[0], sel[-1], nout)).astype(int)
        check(np.array_equal(idx, exp),
              f"window indices {first}-{last}/{nout}")
        check(len(np.unique(idx)) == nout, "window distinct")

    # The real expeSiteAlpha table, when the location is there: must reproduce
    # the manifest's golden indices exactly.
    if os.path.exists(expeSiteAlpha_HYPER):
        wl = np.array(json.load(open(expeSiteAlpha_HYPER))["bands"]["wavelength"])
        man = json.load(open(os.path.join(HERE, "golden", "manifest.json")))
        p = os.path.join(tmp, "wl.txt")
        wl_file(p, wl)
        out, _ = run(["--emit-window", p, "400", "1390", "100"])
        idx = [int(x) for x in out[1:]]
        check(idx == man["expeSiteAlpha_400_1390"]["band_indices_100"],
              "expeSiteAlpha400 manifest indices")
        # select:100 over the full range == win100 golden indices.
        out, _ = run(["--emit-window", p, repr(float(wl[0])),
                      repr(float(wl[-1])), "100"])
        idx = [int(x) for x in out[1:]]
        check(idx == man["expeSiteAlpha"]["band_indices_100"],
              "expeSiteAlpha win100 manifest indices")
        out, _ = run(["--emit-window", p, repr(float(wl[0])),
                      repr(float(wl[-1])), "191"])
        idx = [int(x) for x in out[1:]]
        check(idx == man["expeSiteAlpha"]["band_indices_191"],
              "expeSiteAlpha win191 manifest indices")

    # Failure modes.
    p = os.path.join(tmp, "wl.txt")
    wl_file(p, np.arange(400, 500, 1.0))
    out, _ = run(["--emit-window", p, "900", "910", "10"])
    check(out and out[0] == "code -6", "window empty fails")
    out, _ = run(["--emit-window", p, "420", "424", "10"])
    check(out and out[0] == "code -6", "window too narrow fails")
    check(any("too narrow" in ln for ln in out[1:]), "narrow message")


def test_hyperion():
    out, _ = run(["--emit-hyperion", "400", "100"])
    check(out and out[0] == "code 0", "hyperion rc")
    c = np.array([float(x) for x in out[1:]])
    check(len(c) == 100, "hyperion count")
    check(abs(c[0] - 426.82) < 0.01, "hyperion B8")
    check(abs(c[49] - 925.41) < 0.01, "hyperion B57")
    check(abs(c[50] - 912.45) < 0.01, "hyperion B77")
    check(abs(c[99] - 1406.84) < 0.01, "hyperion B126")
    d = np.diff(c)
    # The B57 -> B77 step crosses the VNIR/SWIR overlap gap backwards;
    # everything else advances by ~10 nm.
    check(np.all(d[np.arange(99) != 49] > 8) and d[49] < 0,
          "hyperion spacing")
    out, _ = run(["--emit-hyperion", "2400", "10"])
    check(out and out[0] == "code -6", "hyperion tail fails")


def ref_resample(swl, sfw, twl, tfw):
    """Analytic overlap integrals, rows normalised (float64).

    Per-element math.exp, not numpy's vectorised exp: the two libm
    paths can differ by an ulp right at the float64 underflow
    boundary, which flips whole far rows between all-zero (0/0 ->
    NaN here) and denormal (the C side normalises those to a valid
    row).  math.exp wraps the same glibc exp() the C binary links,
    so the comparison is exact up to the float32 output storage.
    All intermediates are Python floats (float64), mirroring the C
    double accumulation; the inputs are the float32-cast values the
    C binary sees.
    """
    f2s = 2.3548200450309493
    W = np.empty((len(twl), len(swl)))
    for i, t in enumerate(twl):
        t = float(t)
        st = (10.0 if tfw is None else float(tfw[i])) / f2s
        row = np.empty(len(swl))
        for j, s in enumerate(swl):
            d = float(s) - t
            if sfw is None:
                row[j] = math.exp(-d * d / (2 * st * st))
            else:
                ss = float(sfw[j]) / f2s
                v = ss * ss + st * st
                row[j] = (ss * st / math.sqrt(v)) * math.exp(
                    -d * d / (2 * v))
        W[i] = row / row.sum()
    return W


def test_resample(tmp):
    rng = np.random.default_rng(0)
    for trial in range(3):
        nsrc = int(rng.integers(20, 60))
        swl = np.sort(rng.uniform(400, 1500, nsrc))
        swl = np.round(swl * 10) / 10
        sfw = None if trial == 0 else rng.uniform(2, 12, nsrc)
        ntgt = int(rng.integers(10, 40))
        twl = np.round(rng.uniform(swl[0] + 20, swl[-1] - 20, ntgt), 2)
        tfw = None
        sp = os.path.join(tmp, "swl.txt")
        wp = os.path.join(tmp, "twl.txt")
        fp = os.path.join(tmp, "sfw.txt")
        wl_file(sp, swl)
        wl_file(wp, twl)
        if sfw is None:
            farg = "-"
        else:
            wl_file(fp, sfw)
            farg = fp
        out, _ = run(["--emit-resample", sp, farg, wp, "-"])
        check(out and out[0] == "code 0", f"resample rc {trial}")
        W = np.array([float(x) for x in out[1:]]).reshape(ntgt, nsrc)
        R = ref_resample(swl.astype(np.float32),
                         None if sfw is None else sfw.astype(np.float32),
                         twl.astype(np.float32), None)
        # float32 storage + float64 normalisation: ~1e-6 agreement.
        check(np.allclose(W, R, rtol=1e-5, atol=1e-6),
              f"resample matrix {trial}")
        check(np.allclose(W.sum(axis=1), 1.0, atol=1e-5),
              f"resample row sums {trial}")
        check(np.all(W >= 0), f"resample non-negative {trial}")

    # Coverage failure: target beyond the source range.
    sp = os.path.join(tmp, "swl.txt")
    wp = os.path.join(tmp, "twl.txt")
    wl_file(sp, np.arange(400, 1000, 10.0))
    wl_file(wp, [1500.0])
    out, _ = run(["--emit-resample", sp, "-", wp, "-"])
    check(out and out[0] == "code -6", "coverage failure")
    check(any("outside" in ln for ln in out[1:]), "coverage message")


def main():
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        test_window(tmp)
        test_hyperion()
        test_resample(tmp)
    if fails:
        print(f"{len(fails)} check(s) failed", file=sys.stderr)
        return 1
    print("test_spectral.py: all cross-checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())