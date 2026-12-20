#!/usr/bin/env python3
"""P3 driver for src/prep.c:

  - --roundtrip: the tile/assemble round-trip of a deterministic cube
    with NaN pixels is checked against numpy (per-pixel weight sums
    == 1, reflect-padding round-trip, overlap-0 exactness);
  - the built-in checks of the binary (scale, GSD, band selection,
    tiling) run first.

Run:  tests/.venv/bin/python tests/test_prep.py   (build/ must exist)
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_prep")

fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
        print(f"FAIL: {what}")


def gen(x, y, z):
    """The deterministic cube (tests/test_prep.c:gen)."""
    if ((x * 3 + y * 5 + z * 11) % 23) == 0:
        return np.nan
    return float((x * 7 + y * 13 + z * 29) % 1000) / 250.0 - 2.0


def gen_cube(w, h, b):
    return np.array([[gen(x, y, z) for z in range(b)]
                     for y in range(h) for x in range(w)],
                    dtype=np.float32).reshape(h, w, b)


def roundtrip(tmp, w, h, b, tile, overlap, exact):
    out = os.path.join(tmp, f"rt_{w}_{h}_{b}_{tile}_{overlap}.bin")
    r = subprocess.run([BIN, "--roundtrip", str(w), str(h), str(b),
                        str(tile), str(overlap), out], capture_output=True,
                       text=True)
    check(r.returncode == 0, f"roundtrip {w}x{h}x{b} t{tile} o{overlap}: "
          f"{r.stderr.strip()}")
    if r.returncode != 0:
        return
    blob = np.fromfile(out, dtype="<f4")
    wsum = blob[:w * h].reshape(h, w)
    rt = blob[w * h:].reshape(h, w, b)
    check(np.all(np.abs(wsum - 1.0) < 1e-5),
          f"roundtrip {tile}/{overlap}: weight sums == 1")
    exp = gen_cube(w, h, b)
    check(np.array_equal(np.isnan(rt), np.isnan(exp)),
          f"roundtrip {tile}/{overlap}: NaN mask")
    fin = ~np.isnan(exp)
    if exact:
        # No overlap: every weight is 1, the round-trip is the identity.
        check(np.array_equal(rt[fin], exp[fin]),
              f"roundtrip {tile}/{overlap}: exact identity")
    else:
        check(np.allclose(rt[fin], exp[fin], rtol=1e-5, atol=1e-6),
              f"roundtrip {tile}/{overlap}: cross-fade round-trip")


def main():
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built", file=sys.stderr)
        return 1
    r = subprocess.run([BIN], capture_output=True, text=True)
    check(r.returncode == 0, f"built-in checks: {r.stderr.strip()}")

    with tempfile.TemporaryDirectory() as tmp:
        # Overlapped tiling in both axes, deep reflection padding
        # (tile > cube), NaN pixels, odd sizes. All cases keep
        # overlap <= tile/2 (stride >= tile/2), the region where the
        # cross-fade weights are a partition of unity (wsum == 1);
        # the P3 default for 64px tiles is overlap 16 (stride 48).
        roundtrip(tmp, 37, 23, 3, 16, 4, exact=False)
        roundtrip(tmp, 5, 5, 1, 64, 0, exact=True)   # tile >> cube
        roundtrip(tmp, 100, 100, 2, 64, 16, exact=False)  # P3 defaults
        roundtrip(tmp, 100, 100, 2, 64, 32, exact=False)  # tile/2 edge
        roundtrip(tmp, 64, 64, 1, 64, 0, exact=True)      # exact fit
        roundtrip(tmp, 13, 7, 2, 8, 4, exact=False)

    if fails:
        print(f"{len(fails)} check(s) failed", file=sys.stderr)
        return 1
    print("test_prep.py: all cross-checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())