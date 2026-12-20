"""pytest configuration for the hscl Python module tests.

MODULE:     hscl tests
AUTHOR(S):  Yann Chemin
PURPOSE:    Point HSCL_LIBRARY at the in-tree build (build/libhscl.so.0)
            when it exists, so the tests run against the tree's own
            library without installing anything.

SPDX-License-Identifier: Unlicense
"""

import os
import sys
from pathlib import Path

# The in-tree package: python/hscl (no install needed to run the tests).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BUILD = Path(__file__).resolve().parents[2] / "build"

if not os.environ.get("HSCL_LIBRARY"):
    for name in ("libhscl.so.0.1.0", "libhscl.so.0", "libhscl.so"):
        cand = BUILD / name
        if cand.exists():
            os.environ["HSCL_LIBRARY"] = str(cand)
            break

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden"