#!/usr/bin/env python3
# MODULE: tests/ref/expeSiteAlpha_extract.py
# AUTHOR(S): Yann Chemin
# PURPOSE: Extract one pixel window (all bands) of a GRASS raster3d cube to a
#          .npy file, for the hscl golden dumps (TODO.md P0.4/P0.5). Runs
#          INSIDE a GRASS session:
#              grass <location>/<mapset> --exec python3 expeSiteAlpha_extract.py \
#                  <map> <x0> <y0> <w> <h> <out.npy>
#          Read path: r3.what flags=z — the only one verified to work with
#          GRASS 8.6 grid3/<map>/{cellhd,cell} maps (the standalone
#          libras3d 0.1.3 cannot open them; TODO.md risk 9). The region comes
#          from the map's cellhd file (plain "Key: value" text), located via
#          `g.mapset -p`; GRASS 8.6 layout grid3/<map>/cellhd with a fallback
#          to the 8.4 layout (grid3hd/<map>). Row order of r3.what output:
#          y-then-x, each row east|north|band0..bandN-1, NULL = '*'.
#          Output .npy: shape (h, w, nbands), float32, NaN where NULL.
# SPDX-License-Identifier: Unlicense
"""r3.what window extractor (see module header)."""

import os
import sys


def find_cellhd(db, loc, mapset, name):
    """Return the cellhd file path for `name`, both known GRASS layouts."""
    candidates = [
        # GRASS >= 8.5: per-map directory
        os.path.join(db, loc, mapset, "grid3", name, "cellhd"),
        # GRASS 8.4 and older: single header file
        os.path.join(db, loc, mapset, "grid3hd", name),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("no cellhd for " + name + "; looked in:\n  " +
                            "\n  ".join(candidates))


def parse_cellhd(path):
    hd = {}
    with open(path) as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                hd[k.strip()] = v.strip()
    return {
        "north": float(hd["North"]),
        "west": float(hd["West"]),
        "ns_res": abs(float(hd["n-s resol"])),
        "ew_res": abs(float(hd["e-w resol"])),
        "rows": int(hd["nofRows"]),
        "cols": int(hd["nofCols"]),
        "depths": int(hd["nofDepths"]),
    }


def main(argv):
    if len(argv) != 7:
        print(__doc__)
        return 2
    name, x0, y0, w, h, out = argv[1], *map(int, argv[2:6]), argv[6]

    import numpy as np
    from grass.script import core as gcore

    # map@mapset support; session paths from g.gisenv (g.mapset -p prints
    # only the bare mapset name on GRASS 8.6)
    mapset = None
    if "@" in name:
        name, mapset = name.split("@", 1)
    gis = {k: v.strip().strip("';\"") for k, v in gcore.parse_command("g.gisenv").items()}
    mapset = mapset or gis["MAPSET"]

    reg = parse_cellhd(find_cellhd(gis["GISDBASE"], gis["LOCATION_NAME"],
                                   mapset, name))
    if not (0 <= x0 and x0 + w <= reg["cols"] and 0 <= y0 and y0 + h <= reg["rows"]):
        print(f"window {x0},{y0} {w}x{h} outside region "
              f"{reg['cols']}x{reg['rows']}", file=sys.stderr)
        return 1

    pts = []
    for j in range(h):
        for i in range(w):
            # Pixel (x0+i, y0+j) centre, 0-based from the NW corner.
            e = reg["west"] + (x0 + i + 0.5) * reg["ew_res"]
            n = reg["north"] - (y0 + j + 0.5) * reg["ns_res"]
            pts.append(f"{e:.6f},{n:.6f}")

    out_txt = gcore.read_command(
        "r3.what", flags="z", input=f"{name}@{mapset}", coordinates=",".join(pts)
    )
    rows = [ln for ln in out_txt.strip().splitlines() if ln]
    if len(rows) != w * h:
        print(f"expected {w * h} rows, got {len(rows)}", file=sys.stderr)
        return 1
    depths = reg["depths"]
    nfields = len(rows[0].split("|"))
    if nfields != 2 + depths:
        print(f"expected {2 + depths} fields, got {nfields}", file=sys.stderr)
        return 1
    arr = np.full((h, w, depths), np.nan, dtype=np.float32)
    for k, ln in enumerate(rows):
        f = ln.split("|")
        j, i = divmod(k, w)
        for z in range(depths):
            v = f[2 + z]
            if v != "*":
                arr[j, i, z] = float(v)
    np.save(out, arr)
    nul = int(np.isnan(arr).sum())
    print(f"{out}: {arr.shape} from {name}@{mapset}, {nul} NULL voxels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))