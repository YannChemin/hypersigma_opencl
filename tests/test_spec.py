#!/usr/bin/env python3
"""P5 driver for src/spec.c: the C spectral encoder against the P0.4
golden dumps (TODO.md Section 6).

Two input chains, both dumped by PyTorch in tests/reference.py:
  rand_input.npy    -> spec_map / spec_block00..11 / spec_tokens
  expeSiteAlpha400_input.npy -> expeSiteAlpha400_spec_*   (the real expeSiteAlpha window)

The front end is verified structurally first: the spec_flat golden
(patch_embed output, flatten+transpose) must be the bit-exact
transpose view of the input - NUM_TOKENS == in_chans makes the
AdaptiveAvgPool1d band pooling the identity, so spat_map consumes the
NCHW input rows directly.

Tolerances (fp32): every stage (spat_map and blocks included)
relative L2 <= 1e-4; the final tokens relative L2 <= 5e-4 and cosine
>= 0.9999 per token. fp16: final tokens cosine >= 0.999 per token.
A batched run (B = 2, the same tile twice) must be bit-identical to
the B = 1 run: the batch folds into the GEMM rows and each element's
accumulation order is independent of the tiling.

Profiles: the default (auto) one, then the forced cpu one (skipped
when the machine has no CPU OpenCL device). Skipped entirely when the
checkpoint or a golden is absent.

Run:  tests/.venv/bin/python tests/test_spec.py   (build/ must exist)
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_spec")
GOLDEN = os.path.join(HERE, "golden")
MODELS = os.environ.get("HSCL_MODELS",
                        os.path.join(os.path.expanduser("~"), "models",
                                     "hypersigma"))
CKPT = os.path.join(MODELS, "spec-vit-base-ultra-checkpoint-1599.pth")

fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
        print(f"FAIL: {what}")


def rel_l2(got, exp):
    e = np.linalg.norm(got - exp)
    n = np.linalg.norm(exp)
    return float(e / n) if n > 0 else float(e)


def cos_rows(got, exp):
    """Per-token cosine similarity (rows of [B * 100, 768])."""
    g = got.astype(np.float64)
    e = exp.astype(np.float64)
    num = (g * e).sum(axis=1)
    den = np.linalg.norm(g, axis=1) * np.linalg.norm(e, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(den > 0, num / np.where(den > 0, den, 1.0), 1.0)
    return c


def run_encoder(tmp, prefix, input_arr, precision, profile=None):
    """Write the raw NCHW input, run the binary, return the stage dict
    or None on failure."""
    inp = os.path.join(tmp, f"{prefix}_in.bin")
    input_arr.astype("<f4").tofile(inp)
    cmd = [BIN, "--run", CKPT, str(input_arr.shape[0]), inp,
           os.path.join(tmp, prefix)]
    if precision:
        cmd += ["--precision", precision]
    if profile:
        cmd += ["--profile", profile]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        check(False, f"run {prefix} ({precision or 'fp32'}): "
              f"{r.stderr.strip() or r.stdout.strip()}")
        return None
    stages = {}
    m = input_arr.shape[0] * 100 * 768
    for name in ["map"] + [f"block{i:02d}" for i in range(12)] + ["tokens"]:
        p = os.path.join(tmp, f"{prefix}.{name}.bin")
        if not os.path.exists(p):
            check(False, f"run {prefix}: missing {name} dump")
            return None
        stages[name] = np.fromfile(p, dtype="<f4").reshape(-1, 768)
        if stages[name].size != m:
            check(False, f"run {prefix}: {name} has {stages[name].size} "
                  f"values, expected {m}")
            return None
    return stages


def compare_chain(tmp, input_npy, gprefix, precision,
                  profile=None, batched=False):
    """One (chain, precision, profile) combination."""
    x = np.load(os.path.join(GOLDEN, input_npy))
    label = f"{input_npy} [{precision or 'fp32'}" \
            f"{',' + profile if profile else ''}]"

    if batched:
        # B = 2 with the same tile twice: bit-identical to B = 1.
        xb = np.concatenate([x, x], axis=0)
        st_b = run_encoder(tmp, "batch", xb, precision, profile)
        st_1 = run_encoder(tmp, "single", x, precision, profile)
        if st_b and st_1:
            check(np.array_equal(st_b["tokens"][:100], st_1["tokens"]),
                  f"{label} batched B=2 == B=1 (bitwise)")
            check(np.array_equal(st_b["tokens"][100:], st_1["tokens"]),
                  f"{label} batched tile 2 == tile 1 (bitwise)")
        return

    st = run_encoder(tmp, "run", x, precision, profile)
    if not st:
        return
    fp16 = precision == "fp16"

    if not fp16:
        # spat_map + every block: relative L2 <= 1e-4 (fp32; for
        # fp16 Section 6 only constrains the final tokens).
        for name in ["map"] + [f"block{i:02d}" for i in range(12)]:
            gp = os.path.join(GOLDEN, f"{gprefix}{name}.npy")
            if not os.path.exists(gp):
                check(False, f"{label}: golden {name} missing")
                continue
            exp = np.load(gp).reshape(-1, 768)
            rl = rel_l2(st[name], exp)
            check(rl <= 1e-4, f"{label} {name}: rel L2 {rl:.3e} > 1e-4")

    # Final tokens.
    gp = os.path.join(GOLDEN, f"{gprefix}tokens.npy")
    if os.path.exists(gp):
        exp = np.load(gp).reshape(-1, 768)
        cs = cos_rows(st["tokens"], exp)
        if fp16:
            check(cs.min() >= 0.999,
                  f"{label} tokens: min cosine {cs.min():.6f} < 0.999")
        else:
            rl = rel_l2(st["tokens"], exp)
            check(rl <= 5e-4, f"{label} tokens: rel L2 {rl:.3e} > 5e-4")
            check(cs.min() >= 0.9999,
                  f"{label} tokens: min cosine {cs.min():.6f} < 0.9999")
    print(f"  {label}: done")


def main():
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built", file=sys.stderr)
        return 0
    if not os.path.exists(CKPT):
        print(f"SKIP: checkpoint {CKPT} missing", file=sys.stderr)
        return 0
    chains = [("rand_input.npy", "spec_")]
    if os.path.exists(os.path.join(GOLDEN, "expeSiteAlpha400_input.npy")):
        chains.append(("expeSiteAlpha400_input.npy", "expeSiteAlpha400_spec_"))
    else:
        print("note: expeSiteAlpha400 goldens missing, random-tile chain only")

    with tempfile.TemporaryDirectory(prefix="hscl_spec_") as tmp:
        for input_npy, gprefix in chains:
            if not os.path.exists(os.path.join(GOLDEN, input_npy)):
                print(f"note: {input_npy} missing, skipped")
                continue
            x = np.load(os.path.join(GOLDEN, input_npy))
            # Front-end structure: the flatten+transpose golden must be
            # the bit-exact transpose view of the NCHW input (the
            # AdaptiveAvgPool1d band pooling is the identity).
            gp = os.path.join(GOLDEN, f"{gprefix}flat.npy")
            if os.path.exists(gp):
                flat = np.load(gp)
                view = x.reshape(x.shape[0], 100, 4096).transpose(0, 2, 1)
                check(np.array_equal(flat, view),
                      f"{input_npy}: {gprefix}flat != transpose(input)")
            x.astype("<f4").tofile(os.path.join(tmp, "in.bin"))
            # Default profile, fp32.
            compare_chain(tmp, input_npy, gprefix, None)
            # fp16 (same device).
            compare_chain(tmp, input_npy, gprefix, "fp16")
            # Batched B=2 must fold into the B=1 result bitwise.
            compare_chain(tmp, input_npy, gprefix, None, batched=True)
            # Forced cpu profile (PoCL): probe first; a machine without
            # a CPU device fails with "no usable device", a skip.
            probe = subprocess.run(
                [BIN, "--run", CKPT, "1", os.path.join(tmp, "in.bin"),
                 os.path.join(tmp, "probe"), "--profile", "cpu"],
                capture_output=True, text=True)
            if probe.returncode != 0:
                if "no usable device" in probe.stderr:
                    print("  (no CPU OpenCL device: cpu profile skipped)")
                    continue
                check(False, f"cpu profile: {probe.stderr.strip()}")
                continue
            compare_chain(tmp, input_npy, gprefix, None, profile="cpu")
    if fails:
        print(f"{len(fails)} check(s) failed")
        return 1
    print("test_spec.py: all cross-checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())