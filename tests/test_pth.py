#!/usr/bin/env python3
"""P1.2 unit test for src/pth.c against the references:

  - names and shapes: identical lines (same order) to tools/pthshapes.py,
    which reads the pickle with a stub unpickler and no torch;
  - bytes: identical to what PyTorch loads, for a deterministic subset
    of tensors per checkpoint (all small ones, the first/last few, and
    every 25th tensor of the state dict);
  - a non-zip file must fail loudly (non-zero exit, message on stderr).

Run:  tests/.venv/bin/python tests/test_pth.py   (build/ must exist)
PyTorch is used here only, never at run time (TODO.md section 1).
"""
import gc
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_pth")
MODELS = os.path.expanduser("~/models/hypersigma")
CHECKPOINTS = [
    "spat-vit-base-ultra-checkpoint-1599.pth",
    "spec-vit-base-ultra-checkpoint-1599.pth",
    "hypersigma_gaussian_noise_model.pth",
    "hypersigma_complex_noise_model.pth",
]
# pthshapes.py prints state-dict tensors with their root-key prefix
# ("model.", "net."); other root values (optimizer., scaler., epoch ...)
# must be filtered out of the diff.
LINE = re.compile(r"^(state_dict|model|net)\.\S+\s+\(")


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def check_names_shapes(path, bin_):
    py = run([sys.executable, os.path.join(ROOT, "tools", "pthshapes.py"),
              path], text=True)
    if py.returncode != 0:
        raise RuntimeError(f"pthshapes.py failed on {path}:\n{py.stderr}")
    py_lines = [ln for ln in py.stdout.splitlines() if LINE.match(ln)]
    c = run([bin_, path, "--list"], text=True)
    if c.returncode != 0:
        raise RuntimeError(f"test_pth --list failed on {path}:\n{c.stderr}")
    c_lines = c.stdout.splitlines()
    if py_lines != c_lines:
        only_py = [ln for ln in py_lines if ln not in c_lines]
        only_c = [ln for ln in c_lines if ln not in py_lines]
        raise RuntimeError(
            f"name/shape mismatch in {os.path.basename(path)}:\n"
            f"  only in pthshapes.py ({len(only_py)}): {only_py[:5]}\n"
            f"  only in test_pth ({len(only_c)}): {only_c[:5]}")
    return py_lines


def select_tensors(sd):
    """Deterministic byte-comparison subset: first/last few, every small
    tensor, every 25th tensor overall."""
    items = list(sd.items())
    n = len(items)
    sel = {0, 1, 2, n - 3, n - 2, n - 1}
    sel |= {i for i, (_, v) in enumerate(items) if v.numel() <= 4096}
    sel |= set(range(0, n, 25))
    return [items[i] for i in sorted(sel) if 0 <= i < n]


def check_bytes(path, bin_, lines):
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    root = "model" if "model" in ck else "net"
    sd = ck[root]
    names = [ln[:60].strip()[len(root) + 1:] for ln in lines]
    if set(names) != set(sd.keys()):
        raise RuntimeError(f"{os.path.basename(path)}: name sets differ "
                           f"({len(names)} vs {len(sd)})")
    by_name = dict(sd.items())
    n_checked = 0
    for key, val in select_tensors(sd):
        r = run([bin_, path, "--tensor", key])
        if r.returncode != 0:
            raise RuntimeError(f"--tensor {key} failed: "
                               f"{r.stderr.decode(errors='replace')}")
        got = np.frombuffer(r.stdout, dtype="<f4")
        ref = val.detach().cpu().contiguous().numpy()
        if got.size != ref.size:
            raise RuntimeError(f"{key}: {got.size} vs {ref.size} elements")
        got = got.reshape(ref.shape)
        if not np.array_equal(got, ref):
            bad = int(np.argmax(got != ref))
            raise RuntimeError(f"{key}: byte mismatch at {bad}: "
                               f"{got[bad]} vs {ref[bad]}")
        n_checked += 1
    del ck, sd, by_name
    gc.collect()
    return n_checked


def check_rejects_junk(bin_):
    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
        f.write(b"this is not a zip archive\n")
        junk = f.name
    try:
        r = run([bin_, junk, "--list"])
        if r.returncode == 0:
            raise RuntimeError("test_pth accepted a non-zip file")
        if not r.stderr:
            raise RuntimeError("test_pth failed silently on a non-zip file")
    finally:
        os.unlink(junk)


def main():
    if not os.path.exists(BIN):
        sys.exit(f"{BIN} not found: build first (cmake -B build && "
                 f"cmake --build build)")
    check_rejects_junk(BIN)
    print("non-zip file rejected loudly: OK")
    for name in CHECKPOINTS:
        path = os.path.join(MODELS, name)
        if not os.path.exists(path):
            sys.exit(f"missing checkpoint {path}")
        lines = check_names_shapes(path, BIN)
        n_bytes = check_bytes(path, BIN, lines)
        print(f"{name}: {len(lines)} tensors, names/shapes match "
              f"pthshapes.py, {n_bytes} byte-checked against torch: OK")


if __name__ == "__main__":
    main()
