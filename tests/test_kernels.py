#!/usr/bin/env python3
"""P2 driver for the OpenCL kernels.

Runs the C unit-test binary (tests/test_kernels.c), which checks every
kernel against a double-precision host reference:

  - default profile (auto), fp32;
  - the same in fp16 (inputs quantised to IEEE half first);
  - the forced cpu profile (PoCL), skipped when no CPU device exists;
  - HSCL_DEBUG logs the selected device and profile reason.

On top of that, the GEMM case is cross-checked against numpy: the
binary re-runs the 37x53x101 GELU+bias+residual case with --emit-gemm,
dumping the exact inputs and kernel results, and this script recomputes
the reference with numpy (an independent implementation) and compares.

Run:  tests/.venv/bin/python tests/test_kernels.py   (build/ must exist)
"""
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_kernels")


def run(args, env=None, expect_ok=True, label=""):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run([BIN] + args, capture_output=True, text=True, env=e)
    out = p.stdout + p.stderr
    print(f"--- test_kernels {' '.join(args)} {label} -> rc={p.returncode}")
    for line in out.splitlines():
        print("   ", line)
    if expect_ok and p.returncode != 0:
        raise SystemExit(f"test_kernels {' '.join(args)} failed")
    return p


def main():
    if not os.path.exists(BIN):
        raise SystemExit(f"{BIN} not found; build first")

    # Default profile, fp32.
    p = run([])
    if "failures" not in p.stdout:
        raise SystemExit("no summary line")
    n_checks = int(p.stdout.strip().splitlines()[-1].split()[0])
    # 26 on GPU profiles (the barrier layernorm runs too), 24 when the
    # cpu profile is the only device (PoCL crashes on that kernel).
    if n_checks not in (24, 26):
        raise SystemExit(f"expected 24 or 26 checks, got {n_checks}")

    # fp16 storage.
    run(["--precision", "fp16"])

    # Forced cpu profile: runs on PoCL; a machine without a CPU device
    # fails with "no usable device", which is a skip, not an error.
    p = run(["--profile", "cpu"], expect_ok=False, label="(cpu)")
    if p.returncode != 0 and "no usable device" in p.stderr:
        print("    (no CPU OpenCL device: skipped)")
    elif p.returncode != 0:
        raise SystemExit("cpu profile run failed")

    # The device selection must be logged with HSCL_DEBUG.
    p = run([], env={"HSCL_DEBUG": "1"}, label="(HSCL_DEBUG)")
    if "OpenCL device" not in p.stderr:
        raise SystemExit("HSCL_DEBUG did not log the device")

    # numpy cross-check of the GEMM case.
    with tempfile.TemporaryDirectory(prefix="hscl-gemm-") as d:
        run(["--emit-gemm", d])
        with open(os.path.join(d, "meta.txt")) as f:
            parts = f.read().split()
        M, N, K, transb, nb, nb1, lda, ldb, ldc = (int(x) for x in parts[:9])
        alpha = float(parts[9])
        act, use_bias, use_r, sa0 = (int(x) for x in parts[10:])

        rd = lambda name: np.fromfile(os.path.join(d, name), "<f4")
        A = rd("A.f32")
        B = rd("B.f32")
        Ck = rd("C.f32")
        bias = rd("bias.f32") if use_bias else None
        R = rd("R.f32") if use_r else None

        na = nb // nb1
        A = A.reshape(na * M, K)
        B = B.reshape(N, K) if transb else B.reshape(K, N)
        # Batched contract with sa1 = sb0 = 0: batch b uses A part
        # b // nb1 and B part b % nb1.
        ref = np.empty(nb * M * N, dtype=np.float64)
        for b in range(nb):
            ap = A[(b // nb1) * M:(b // nb1 + 1) * M, :]
            bp = B[(b % nb1) * N:(b % nb1 + 1) * N, :] if transb else \
                B[:, (b % nb1) * N:(b % nb1 + 1) * N]
            s = ap.astype(np.float64) @ (bp.T if transb else bp).astype(
                np.float64)
            s = s * alpha
            if use_bias:
                s = s + bias[None, :]
            if act == 1:  # GELU (erf)
                s = 0.5 * s * (1.0 + np.vectorize(math.erf)(s / math.sqrt(2.0)))
            elif act == 2:
                s = np.maximum(s, 0.0)
            if use_r:
                s = s + R[b * M * N:(b + 1) * M * N].reshape(M, N)
            ref[b * M * N:(b + 1) * M * N] = s.ravel()

        got = Ck.astype(np.float64)
        maxabs = np.max(np.abs(ref))
        tol = 1e-5 * max(1.0, maxabs)
        err = np.max(np.abs(got - ref))
        print(f"--- numpy cross-check: max|err|={err:.3g} tol={tol:.3g} "
              f"max|v|={maxabs:.3g}")
        if err > tol:
            raise SystemExit("numpy cross-check failed")

    print(f"test_kernels: {n_checks} checks + numpy cross-check OK")


if __name__ == "__main__":
    main()