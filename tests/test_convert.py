#!/usr/bin/env python3
"""P1.3 driver for the .pth -> .hscl converter:

  - converts every HyperSIGMA checkpoint to ~/models/hypersigma/<stem>.hscl
    (fp32, encoder tensors only) with the C unit-test binary, which
    verifies the full round trip against the source .pth;
  - parses the produced .hscl independently with numpy (a second
    implementation of the format in src/convert.h): header, table,
    selection rules, alignment;
  - checks fp16 values bit-identical to torch's .half() (round-to-
    nearest-even), on a throwaway conversion of the spatial checkpoint.

Run:  tests/.venv/bin/python tests/test_convert.py   (build/ must exist)
"""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_convert")
MODELS = os.path.expanduser("~/models/hypersigma")
CHECKPOINTS = [
    "spat-vit-base-ultra-checkpoint-1599.pth",
    "spec-vit-base-ultra-checkpoint-1599.pth",
    "hypersigma_gaussian_noise_model.pth",
    "hypersigma_complex_noise_model.pth",
]
ENTRY_FMT = "<II120s"  # name_len, ndim, name; then shape at +128, offsets at +192


def expected_names(sd, keep_decoder=False):
    """The converter's selection rules, restated: strip module./encoder.,
    drop decoder*/mask_token unless kept."""
    out = []
    for k in sd:
        name = k
        if name.startswith("module."):
            name = name[7:]
        if name.startswith("encoder."):
            name = name[8:]
        if not keep_decoder and (name.startswith("decoder")
                                 or name == "mask_token"):
            continue
        out.append(name)
    return out


def stripped_names(sd):
    out = {}
    for k, v in sd.items():
        name = k
        if name.startswith("module."):
            name = name[7:]
        if name.startswith("encoder."):
            name = name[8:]
        out[name] = v
    return out


def parse_hscl(path):
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    magic, version, precision, ntensors, entry_size, header_size, file_size = (
        struct.unpack_from("<8sIIIIQQ", mm, 0))
    assert magic == b"HSCLFMT1", magic
    assert version == 1 and entry_size == 216, (version, entry_size)
    assert header_size == 64 + ntensors * entry_size
    assert file_size == len(mm), (file_size, len(mm))
    entries = []
    for i in range(ntensors):
        off = 64 + i * entry_size
        name_len, ndim, name_blob = struct.unpack_from(ENTRY_FMT, mm, off)
        shape8 = struct.unpack_from("<8q", mm, off + 128)
        data_off, nbytes = struct.unpack_from("<QQ", mm, off + 192)
        assert struct.unpack_from("<Q", mm, off + 208)[0] == 0
        name = bytes(name_blob[:name_len]).decode()
        assert name_blob[name_len] == 0
        shape = tuple(shape8[:ndim])
        assert all(s > 0 for s in shape)
        assert data_off % 64 == 0 and data_off >= header_size
        assert data_off + nbytes <= file_size
        entries.append((name, ndim, shape, data_off, nbytes))
    # Non-overlapping, in file order.
    ends = [e[3] + e[4] for e in entries]
    assert all(ends[i] <= entries[i + 1][3] for i in range(len(entries) - 1))
    return precision, entries, mm


def tensor_values(mm, entry, precision):
    name, ndim, shape, data_off, nbytes = entry
    dt = "<f4" if precision == 0 else "<u2"
    es = 4 if precision == 0 else 2
    return np.frombuffer(mm, dtype=dt, count=nbytes // es,
                         offset=data_off).reshape(shape)


def main():
    if not os.path.exists(BIN):
        sys.exit(f"{BIN} not found: build first (cmake -B build && "
                 f"cmake --build build)")
    import torch

    for name in CHECKPOINTS:
        pth = os.path.join(MODELS, name)
        hscl = os.path.join(MODELS, name[:-4] + ".hscl")
        if not os.path.exists(pth):
            sys.exit(f"missing checkpoint {pth}")
        r = subprocess.run([BIN, pth, hscl], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"convert failed for {name}:\n{r.stderr}")
        # Independent numpy parse of what was written.
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        root = "model" if "model" in ck else "net"
        sd = ck[root]
        want = expected_names(sd)
        by_name = stripped_names(sd)
        precision, entries, mm = parse_hscl(hscl)
        assert precision == 0
        got = [e[0] for e in entries]
        assert got == want, (
            f"{name}: table names/order differ "
            f"({len(got)} vs {len(want)})")
        # A few tensors bit-identical to the source.
        step = max(1, len(entries) // 8)
        for i in range(0, len(entries), step):
            en = entries[i][0]
            ref = by_name[en].detach().cpu().contiguous().numpy()
            got_v = tensor_values(mm, entries[i], precision)
            assert got_v.shape == ref.shape and np.array_equal(got_v, ref), en
        del ck, sd, mm
        print(f"{name}: {len(entries)} tensors -> {os.path.basename(hscl)} "
              f"({os.path.getsize(hscl) / 1e6:.0f} MB): OK")

    # fp16: values bit-identical to torch's .half() (RNE).
    spat = os.path.join(MODELS, CHECKPOINTS[0])
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "spat_fp16.hscl")
        r = subprocess.run([BIN, spat, out, "--fp16"], capture_output=True,
                           text=True)
        if r.returncode != 0:
            sys.exit(f"fp16 convert failed:\n{r.stderr}")
        ck = torch.load(spat, map_location="cpu", weights_only=False)
        sd = ck["model"]
        by_name = stripped_names(sd)
        precision, entries, mm = parse_hscl(out)
        assert precision == 1
        step = max(1, len(entries) // 12)
        for i in range(0, len(entries), step):
            en = entries[i][0]
            ref = by_name[en].detach().cpu().half()
            ref_bits = ref.view(torch.int16).contiguous().numpy()
            ref_bits = ref_bits.view(np.uint16).ravel()
            got_v = tensor_values(mm, entries[i], precision).ravel()
            assert np.array_equal(got_v, ref_bits), en
        del ck, sd, mm
    print("fp16 values bit-identical to torch .half(): OK")


if __name__ == "__main__":
    main()
