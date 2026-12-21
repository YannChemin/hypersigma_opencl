#!/usr/bin/env python3
# MODULE: tests/ref/expeSiteAlpha_probe.py
# AUTHOR(S): Yann Chemin
# PURPOSE: Coarse spatial-validity probe of a GRASS raster3d cube for the
#          P0.5 input-domain study: query one point every <stride> pixels
#          (r3.what flags=z, the only read path verified for GRASS 8.6
#          grid3 maps - TODO.md P0.4) and print "x y 0|1" per probe point
#          (1 = all bands non-NULL). Runs INSIDE a GRASS session:
#              grass <location>/<mapset> --exec python3 expeSiteAlpha_probe.py \
#                  <map> [stride]
#          Coordinates are 0-based pixel indices from the NW corner; the
#          region comes from the map's cellhd (see expeSiteAlpha_extract.py).
# SPDX-License-Identifier: Unlicense
"""Validity probe (see module header)."""

import sys


def main(argv):
    if len(argv) not in (3, 4):
        print(__doc__)
        return 2
    name = argv[1]
    stride = int(argv[2]) if len(argv) > 2 else 128

    import numpy as np  # noqa: F401  (not used here; keeps parity with extractor)
    from grass.script import core as gcore
    from expeSiteAlpha_extract import find_cellhd, parse_cellhd

    mapset = None
    if "@" in name:
        name, mapset = name.split("@", 1)
    gis = {k: v.strip().strip("';\"") for k, v in gcore.parse_command("g.gisenv").items()}
    mapset = mapset or gis["MAPSET"]
    reg = parse_cellhd(find_cellhd(gis["GISDBASE"], gis["LOCATION_NAME"], mapset, name))

    margin = stride
    xs = list(range(margin, reg["cols"] - margin + 1, stride))
    ys = list(range(margin, reg["rows"] - margin + 1, stride))
    pts = [(x, y) for y in ys for x in xs]

    # r3.what in chunks of 2048 points; rows come back in input order
    # (verified 18 Dec 2026), NULL band = '*'.
    valid = {}
    depths = reg["depths"]
    for c0 in range(0, len(pts), 2048):
        chunk = pts[c0:c0 + 2048]
        coords = ",".join(
            f"{reg['west'] + (x + 0.5) * reg['ew_res']:.6f},"
            f"{reg['north'] - (y + 0.5) * reg['ns_res']:.6f}" for x, y in chunk)
        out = gcore.read_command("r3.what", flags="z", input=f"{name}@{mapset}",
                                 coordinates=coords)
        rows = [ln for ln in out.strip().splitlines() if ln]
        if len(rows) != len(chunk):
            print(f"expected {len(chunk)} rows, got {len(rows)}", file=sys.stderr)
            return 1
        for (x, y), ln in zip(chunk, rows):
            f = ln.split("|")
            if len(f) != 2 + depths:
                print(f"expected {2 + depths} fields, got {len(f)}", file=sys.stderr)
                return 1
            valid[(x, y)] = 0 if any(v == "*" for v in f[2:]) else 1

    for (x, y) in pts:
        print(f"{x} {y} {valid[(x, y)]}")
    n_ok = sum(valid.values())
    print(f"# {name}@{mapset}: {n_ok}/{len(pts)} probe points fully valid "
          f"(stride {stride}, {reg['cols']}x{reg['rows']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))