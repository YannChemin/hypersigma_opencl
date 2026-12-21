#!/usr/bin/env python3
"""P8 driver for src/denoise.c: the C denoising graph against the P0.4
golden dumps (TODO.md P8).

Input: denoise_in.npy -- the expeSiteAlpha window min-maxed to [0, 1], the
model's input domain. The binary writes the graph output plus five
stage dumps (img / sf / saf / w / ss).

Tolerances (fp32, auto and cpu profiles): every stage relative L2
<= 1e-4 and the output <= 5e-4. fp16: stages <= 2e-2, output <= 2e-3.

Synthetic noise (the P8 validation, no WDC download): Gaussian noise
with a fixed seed added to the golden window; the denoised output must
stay close to the clean input (PSNR >= 20 dB, mean SAM <= 12 deg) and,
at the higher sigma, beat the noisy input's PSNR. The graph is
contractive: its output sits at the model's reconstruction floor
(~25 dB on this window, ~8.6 deg SAM) rather than tracking the input,
so universal PSNR improvement is *not* the criterion.

Pipeline: a 128x128x191 HWC cube (the window tiled 2x2, one NaN
nodata corner) through --pipeline: the nodata re-mask is exact, a
single 64x64 cube is bitwise identical to the --run path, tiling is
deterministic, and --to-native resamples to an 81-band grid flagged
approximate.

Profiles: the default (auto) one, then the forced cpu one (skipped
when the machine has no CPU OpenCL device). Skipped entirely when the
checkpoint or a golden is absent.

Run:  tests/.venv/bin/python tests/test_denoise.py   (build/ must exist)
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_denoise")
GOLDEN = os.path.join(HERE, "golden")
MODELS = os.environ.get("HSCL_MODELS",
                        os.path.join(os.path.expanduser("~"), "models",
                                     "hypersigma"))
CKPT = os.path.join(MODELS, "hypersigma_gaussian_noise_model.pth")

BANDS, IMG = 191, 64
STAGES = ["img", "sf", "saf", "w", "ss"]

fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
        print(f"FAIL: {what}")


def rel_l2(got, exp):
    e = np.linalg.norm(got - exp)
    n = np.linalg.norm(exp)
    return float(e / n) if n > 0 else float(e)


def psnr(a, ref):
    """Peak 1.0 ([0, 1] domain)."""
    return float(10.0 * np.log10(1.0 / np.mean((a - ref) ** 2)))


def sam_deg(a, b, eps=1e-8):
    """Mean per-pixel spectral angle (degrees) between [C, H, W] cubes."""
    num = (a * b).sum(axis=0)
    den = np.sqrt((a**2).sum(axis=0)) * np.sqrt((b**2).sum(axis=0)) + eps
    return float(np.degrees(np.arccos(np.clip(num / den, -1.0, 1.0))).mean())


def run_binary(args):
    r = subprocess.run(args, capture_output=True, text=True)
    info = {}
    for line in r.stdout.splitlines():
        if line.startswith("dims "):
            info["dims"] = tuple(int(v) for v in line.split()[1:4])
        elif line.startswith("approximate "):
            info["approximate"] = int(line.split()[1])
    return r, info


def run_graph(tmp, prefix, inp_path, precision=None, profile=None):
    """--run on an existing raw NCHW file; return the stage dict."""
    cmd = [BIN, "--run", CKPT, inp_path, os.path.join(tmp, prefix)]
    if precision:
        cmd += ["--precision", precision]
    if profile:
        cmd += ["--profile", profile]
    r, _ = run_binary(cmd)
    if r.returncode != 0:
        check(False, f"run {prefix} ({precision or 'fp32'}"
              f"{',' + profile if profile else ''}): "
              f"{r.stderr.strip() or r.stdout.strip()}")
        return None
    st = {"out": np.fromfile(os.path.join(tmp, f"{prefix}.out.bin"),
                             dtype="<f4")}
    for name in STAGES:
        p = os.path.join(tmp, f"{prefix}.stage_{name}.bin")
        if not os.path.exists(p):
            check(False, f"run {prefix}: missing stage_{name} dump")
            return None
        st[name] = np.fromfile(p, dtype="<f4")
    return st


def compare_golden(tmp, inp_path, precision, profile=None):
    """One (precision, profile) combination against the goldens."""
    label = f"[{precision or 'fp32'}{',' + profile if profile else ''}]"
    st = run_graph(tmp, "run", inp_path, precision, profile)
    if not st:
        return
    fp16 = precision == "fp16"
    stage_tol, out_tol = (2e-2, 2e-3) if fp16 else (1e-4, 5e-4)

    for name in STAGES:
        gp = os.path.join(GOLDEN, f"denoise_stage_{name}.npy")
        if not os.path.exists(gp):
            check(False, f"{label}: golden stage_{name} missing")
            continue
        exp = np.load(gp).ravel()
        rl = rel_l2(st[name], exp)
        check(rl <= stage_tol,
              f"{label} stage_{name}: rel L2 {rl:.3e} > {stage_tol:.0e}")
    gp = os.path.join(GOLDEN, "denoise_out.npy")
    if os.path.exists(gp):
        exp = np.load(gp).ravel()
        rl = rel_l2(st["out"], exp)
        check(rl <= out_tol,
              f"{label} out: rel L2 {rl:.3e} > {out_tol:.0e}")
    print(f"  golden {label}: done")


def noise_check(tmp, clean):
    """Synthetic-noise PSNR / SAM on the golden window (P8 validation)."""
    for sigma in (0.05, 0.1):
        rng = np.random.default_rng(7)
        noisy = np.clip(clean + rng.normal(0.0, sigma, clean.shape)
                        .astype(np.float32), 0.0, 1.0)
        inp = os.path.join(tmp, f"noisy_{sigma}.bin")
        noisy.astype("<f4").tofile(inp)
        st = run_graph(tmp, f"nz{sigma}", inp)
        if not st:
            return
        dn = st["out"].reshape(BANDS, IMG, IMG)
        p_dn, p_no = psnr(dn, clean), psnr(noisy, clean)
        s_dn, s_no = sam_deg(dn, clean), sam_deg(noisy, clean)
        check(p_dn >= 20.0,
              f"noise s={sigma}: denoised PSNR {p_dn:.2f} dB < 20")
        check(s_dn <= 12.0,
              f"noise s={sigma}: denoised SAM {s_dn:.3f} deg > 12")
        if sigma == 0.1:
            # At noise dominating the signal the denoiser must win.
            check(p_dn > p_no,
                  f"noise s={sigma}: denoised PSNR {p_dn:.2f} not above "
                  f"noisy {p_no:.2f}")
        print(f"  noise s={sigma}: PSNR {p_no:.2f} -> {p_dn:.2f} dB, "
              f"SAM {s_no:.3f} -> {s_dn:.3f} deg")


def pipeline_check(tmp, clean, in_path):
    """The full-cube pipeline: nodata, tiling, determinism, to-native."""
    st = run_graph(tmp, "run", in_path)  # the --run reference below
    if not st:
        return
    chw = np.transpose(clean, (1, 2, 0))                 # [64, 64, 191]
    cube = np.concatenate([np.concatenate([chw, chw], 1),
                           np.concatenate([chw, chw], 1)], 0)
    cube[0:4, 0:4, :] = np.nan                          # nodata corner
    cpath = os.path.join(tmp, "cube128.bin")
    cube.astype("<f4").tofile(cpath)

    def pipe(prefix, extra):
        cmd = [BIN, "--pipeline", CKPT, cpath, os.path.join(tmp, prefix),
               "--dims", "128", "128", "191"] + extra
        r, info = run_binary(cmd)
        if r.returncode != 0:
            check(False, f"pipeline {prefix}: "
                  f"{r.stderr.strip() or r.stdout.strip()}")
            return None
        return (np.fromfile(os.path.join(tmp, f"{prefix}.out.bin"),
                            dtype="<f4"), info)

    # scale none + overlap tiling: nodata re-mask exact, deterministic.
    o1, i1 = pipe("p_none", ["--scale", "none", "--overlap", "8"])
    if o1 is None:
        return
    o1 = o1.reshape(128, 128, BANDS)
    check(i1.get("dims") == (128, 128, BANDS),
          f"pipeline dims {i1.get('dims')} != (128, 128, {BANDS})")
    check(i1.get("approximate") == 0, "pipeline: approximate flag set")
    check(int(np.isnan(o1).sum()) == 4 * 4 * BANDS,
          f"pipeline nodata: {int(np.isnan(o1).sum())} NaN, "
          f"expected {4 * 4 * BANDS}")
    fin = o1[~np.isnan(o1)]
    check(np.isfinite(fin).all(), "pipeline: non-finite output")
    o2, _ = pipe("p_none2", ["--scale", "none", "--overlap", "8"])
    if o2 is not None:
        # equal_nan: the nodata corner is NaN in both runs.
        check(np.array_equal(o1.reshape(-1), o2.reshape(-1), equal_nan=True),
              "pipeline: two runs not bitwise identical")
    # The default (min-max) scale runs too.
    o3, i3 = pipe("p_minmax", ["--overlap", "8"])
    if o3 is not None and i3.get("dims") != (128, 128, BANDS):
        check(False, f"pipeline minmax dims {i3.get('dims')}")

    # A single 64x64 cube with --scale none is the --run graph bitwise.
    s64 = os.path.join(tmp, "cube64.bin")
    np.ascontiguousarray(np.transpose(clean, (1, 2, 0))).astype("<f4") \
        .tofile(s64)
    r, info = run_binary([BIN, "--pipeline", CKPT, s64,
                          os.path.join(tmp, "p64"), "--dims", "64", "64",
                          "191", "--scale", "none"])
    if r.returncode != 0:
        check(False, f"pipeline 64: {r.stderr.strip()}")
        return
    a = np.fromfile(os.path.join(tmp, "p64.out.bin"), dtype="<f4") \
        .reshape(IMG, IMG, BANDS)
    b = st["out"].reshape(BANDS, IMG, IMG).transpose(1, 2, 0)
    check(np.array_equal(a, b), "pipeline 64x64 not bitwise == --run")

    # --to-native: an 81-band grid inside the source coverage, the
    # inverse resampling is flagged approximate.
    wl = os.path.join(tmp, "tgt_wl.txt")
    np.savetxt(wl, np.arange(450.0, 2451.0, 25.0), fmt="%.1f")
    r, info = run_binary([BIN, "--pipeline", CKPT, cpath,
                          os.path.join(tmp, "p_nat"), "--dims", "128",
                          "128", "191", "--scale", "none", "--overlap", "8",
                          "--to-native", wl])
    if r.returncode != 0:
        check(False, f"pipeline to-native: {r.stderr.strip()}")
        return
    check(info.get("dims") == (128, 128, 81),
          f"to-native dims {info.get('dims')} != (128, 128, 81)")
    check(info.get("approximate") == 1, "to-native: not flagged approximate")
    onat = np.fromfile(os.path.join(tmp, "p_nat.out.bin"), dtype="<f4") \
        .reshape(128, 128, 81)
    check(np.isfinite(onat[~np.isnan(onat)]).all(),
          "to-native: non-finite output")
    print("  pipeline: done")


def main():
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built", file=sys.stderr)
        return 0
    if not os.path.exists(CKPT):
        print(f"SKIP: checkpoint {CKPT} missing", file=sys.stderr)
        return 0
    inp = os.path.join(GOLDEN, "denoise_in.npy")
    if not os.path.exists(inp):
        print(f"SKIP: {inp} missing", file=sys.stderr)
        return 0
    clean = np.load(inp)[0]  # [191, 64, 64] in [0, 1]

    with tempfile.TemporaryDirectory(prefix="hscl_dn_") as tmp:
        clean.astype("<f4").tofile(os.path.join(tmp, "in.bin"))
        in_path = os.path.join(tmp, "in.bin")
        # Default profile, fp32.
        compare_golden(tmp, in_path, None)
        # fp16 (same device).
        compare_golden(tmp, in_path, "fp16")
        # Synthetic noise PSNR / SAM.
        noise_check(tmp, clean)
        # Full-cube pipeline.
        pipeline_check(tmp, clean, in_path)
        # Forced cpu profile (PoCL): probe first; a machine without
        # a CPU device fails with "no usable device", a skip.
        probe = subprocess.run(
            [BIN, "--run", CKPT, in_path, os.path.join(tmp, "probe"),
             "--profile", "cpu"], capture_output=True, text=True)
        if probe.returncode != 0:
            if "no usable device" in probe.stderr:
                print("  (no CPU OpenCL device: cpu profile skipped)")
            else:
                check(False, f"cpu profile: {probe.stderr.strip()}")
        else:
            compare_golden(tmp, in_path, None, profile="cpu")
    if fails:
        print(f"{len(fails)} check(s) failed")
        return 1
    print("test_denoise.py: all cross-checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())