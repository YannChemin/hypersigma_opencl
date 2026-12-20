#!/usr/bin/env python3
"""P7 driver for src/heads.c + src/labels.c: the host heads against
numpy / scipy references (TODO.md P7).

One case per head, on small deterministic synthetic matrices (raw
.bin in, dump_*.bin out):

  kmeans    cosine + euclidean + valid mask - the C partition must be
            internally consistent (labels = argmin over the dumped
            centroids) and its inertia one of the numpy multi-start
            Lloyd inertias; the fixed seed is deterministic.
  ridge     normal equations vs numpy; w and the argmax predictions
            (ties to the smallest class).
  logistic  scipy L-BFGS-B on the same objective: loss and prediction
            agreement; lgrad dumped float64 gradient vs finite
            differences of the numpy loss.
  knn       cosine top-k vote, uniform and weighted, train / query
            validity masks, tie-breaks.
  change    1 - cos, NaN on invalid / zero-norm rows.
  search    cosine sims + bounded top-k.
  mean      mask-selected row mean.
  labels    GDAL raster round-trip through mklabels / lraster, OGR
            GeoJSON rasterisation vs an exact numpy ray-cast replica
            (holes, overwrite order, field vs constant class), tile
            majority.
  e2e       synthetic cube -> feature pipeline -> dense pixels ->
            polygon labels -> ridge / logistic / k-NN on a fixed
            split + k-means (skipped without the checkpoints).

Run:  tests/.venv/bin/python tests/test_heads.py   (build/ must exist)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("HSCL_BUILD", os.path.join(ROOT, "build"))
BIN = os.path.join(BUILD, "test_heads")
MODELS = os.environ.get("HSCL_MODELS",
                        os.path.join(os.path.expanduser("~"), "models",
                                     "hypersigma"))
SPAT_CKPT = os.path.join(MODELS, "spat-vit-base-ultra-checkpoint-1599.pth")
SPEC_CKPT = os.path.join(MODELS, "spec-vit-base-ultra-checkpoint-1599.pth")

BANDS = 100

fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
        print(f"FAIL: {what}")


def rel_l2(got, exp):
    e = np.linalg.norm(np.asarray(got) - np.asarray(exp))
    n = np.linalg.norm(exp)
    return float(e / n) if n > 0 else float(e)


# ----------------------------------------------------------------------
# Binary runner: (returncode, code line, meta fields, stderr).

def run(args):
    r = subprocess.run([BIN] + list(args), capture_output=True, text=True)
    code, meta = None, None
    for line in r.stdout.splitlines():
        if line.startswith("code "):
            code = int(line.split()[1])
        elif line.startswith("meta "):
            meta = line.split()[1:]
    return r.returncode, code, meta, r.stderr


def dump(out, name, dt="<f4"):
    return np.fromfile(os.path.join(out, name), dtype=dt)


# ----------------------------------------------------------------------
# References.

def kmeans_lloyd(W, k, rng=None, C0=None, max_iter=300):
    """Lloyd from k random rows (or the given starting centroids);
    returns (inertia, labels, centroids). Empty clusters keep their
    centre (as in heads.c)."""
    C = (C0.copy() if C0 is not None
         else W[rng.choice(len(W), k, replace=False)].copy())
    labels = None
    for _ in range(max_iter):
        d = ((W[:, None, :] - C[None, :]) ** 2).sum(-1)
        labels = d.argmin(1)
        newC = C.copy()
        for c in range(k):
            m = labels == c
            if m.any():
                newC[c] = W[m].mean(0)
        if np.all(newC == C):
            break
        C = newC
    d = ((W[:, None, :] - C[None, :]) ** 2).sum(-1)
    labels = d.argmin(1)
    inertia = sum(((W[labels == c] - C[c]) ** 2).sum()
                  for c in range(k) if (labels == c).any())
    return inertia, labels, C


def ridge_ref(X, y, lam):
    """numpy normal equations: w [C, dim + 1], predictions."""
    n, dim = X.shape
    C = int(y.max()) + 1
    Xa = np.hstack([X, np.ones((n, 1))])
    A = Xa.T @ Xa
    A[:dim, :dim] += lam * np.eye(dim)  # the intercept is unpenalised
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    B = Xa.T @ Y
    W = np.linalg.solve(A, B).T  # [C, dim + 1]
    pred = (Xa @ W.T).argmax(1)
    return W, pred


def logi_fg_py(w, C, dim, X, y, lam):
    """The C objective in float64: mean NLL + lam / 2 * ||W_feat||^2."""
    w = w.reshape(C, dim + 1)
    Z = X @ w[:, :dim].T + w[:, dim]
    mx = Z.max(1, keepdims=True)
    Zs = Z - mx
    lse = np.log(np.exp(Zs).sum(1)) + mx[:, 0]
    loss = -(Z[np.arange(len(y)), y] - lse).mean()
    loss += 0.5 * lam * (w[:, :dim] ** 2).sum()
    P = np.exp(Zs - lse[:, None])
    P[np.arange(len(y)), y] -= 1.0
    grad = np.empty_like(w)
    grad[:, :dim] = (P.T @ X) / len(y) + lam * w[:, :dim]
    grad[:, dim] = P.sum(0) / len(y)
    return loss, grad.ravel()


def knn_ref(Xtr, ytr, Xq, k, weighted):
    """Cosine top-k vote: (sim desc, train idx asc), ties to the
    smallest class. The training rows are stored float32 after
    normalisation (as hscl_knn_fit does), which the reference
    replicates."""
    def unit32(M):
        n = np.linalg.norm(M.astype(np.float64), axis=1, keepdims=True)
        return np.where(n > 0, M.astype(np.float64) /
                        np.where(n > 0, n, 1.0), 0.0).astype("<f4")

    A = unit32(Xtr).astype(np.float64)
    qn = np.linalg.norm(Xq.astype(np.float64), axis=1)
    out = []
    for i in range(len(Xq)):
        sims = (A @ Xq[i].astype(np.float64) / qn[i]
                if qn[i] > 0 else np.zeros(len(A)))
        order = np.lexsort((np.arange(len(A)), -sims))[:k]
        votes = np.zeros(int(ytr.max()) + 1)
        for j in order:
            votes[ytr[j]] += 1.0 / (1.0 - sims[j] + 1e-3) if weighted \
                else 1.0
        out.append(int(votes.argmax()))
    return np.array(out)


def change_ref(A, B):
    d = (A * B).sum(1)
    na = np.linalg.norm(A.astype(np.float64), axis=1)
    nb = np.linalg.norm(B.astype(np.float64), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where((na > 0) & (nb > 0), d / (na * nb), np.nan)
    return 1.0 - c


def search_ref(q, DB):
    qn = np.linalg.norm(q.astype(np.float64))
    dn = np.linalg.norm(DB.astype(np.float64), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((qn > 0) & (dn > 0),
                        DB.astype(np.float64) @ q / (qn * dn), np.nan)


def rasterize(feats, gt, W, H):
    """Exact replica of point_in_rings (labels.c): even-odd ray cast
    towards -x at the pixel centres, later features overwrite."""
    cls = np.full((H, W), -1, dtype=np.int32)
    for classid, rings in feats:
        for py in range(H):
            wy = gt[3] + (py + 0.5) * gt[5]
            for px in range(W):
                wx = gt[0] + (px + 0.5) * gt[1]
                cross = 0
                for ring in rings:
                    n = len(ring)
                    for i in range(n):
                        x1, y1 = ring[i]
                        x2, y2 = ring[(i + 1) % n]
                        if (y1 > wy) != (y2 > wy):
                            xint = x1 + (wy - y1) * (x2 - x1) / (y2 - y1)
                            if wx < xint:
                                cross += 1
                if cross & 1:
                    cls[py, px] = classid
    return cls


def majority_ref(lab, W, H, tile, x0s, y0s):
    C = max(int(lab.max()) + 1, 0)
    out = []
    for x0, y0 in zip(x0s, y0s):
        counts = np.zeros(max(C, 1), dtype=int)
        for j in range(tile):
            y = y0 + j
            if y < 0 or y >= H:
                continue
            for i in range(tile):
                x = x0 + i
                if x < 0 or x >= W:
                    continue
                c = lab[y, x]
                if c >= 0:
                    counts[c] += 1
        best, bestc = -1, -1
        for c in range(C):
            if counts[c] > best:
                best, bestc = counts[c], c
        out.append(bestc)
    return np.array(out, dtype=np.int32)


def geojson_poly(path, features):
    """features: list of (props dict, list of rings); a ring is a list
    of [x, y]; the rings are closed here (first == last)."""
    gj = {"type": "FeatureCollection", "features": []}
    for props, rings in features:
        gj["features"].append({
            "type": "Feature",
            "properties": props,
            "geometry": {"type": "Polygon", "coordinates": rings},
        })
    with open(path, "w") as f:
        json.dump(gj, f)


# ----------------------------------------------------------------------
# Cases.

def case_kmeans(tmp):
    rng = np.random.default_rng(1)
    # Two blobs + a stray zero-norm row and invalid rows.
    n, dim = 60, 6
    X = np.vstack([rng.normal(3.0, 0.4, (n // 2, dim)),
                   rng.normal(-3.0, 0.4, (n // 2, dim))]).astype("<f4")
    X[7] = 0.0
    valid = np.ones(n, np.uint8)
    valid[::11] = 0
    valid[7] = 1  # the zero row stays valid (stays zero after norm)
    out = os.path.join(tmp, "km")
    os.makedirs(out, exist_ok=True)
    X.tofile(os.path.join(tmp, "x.bin"))
    valid.tofile(os.path.join(tmp, "v.bin"))

    for euclid in (0, 1):
        for seed in (7, 7, 13):
            tag = f"e{euclid}s{seed}"
            rc, code, meta, err = run(
                ["kmeans", os.path.join(tmp, "x.bin"), str(n), str(dim),
                 out, "--k", "2", "--seed", str(seed),
                 "--valid", os.path.join(tmp, "v.bin")] +
                (["--euclidean"] if euclid else []))
            check(rc == 0 and code == 0, f"kmeans {tag}: {err.strip()}")
            if rc or code != 0:
                continue
            C = dump(out, "dump_centroids.bin").reshape(2, dim)
            lab = dump(out, "dump_labels.bin", "<i4")
            iters, inertia = int(meta[1]), float(meta[2])
            check(iters >= 1, f"kmeans {tag}: iters {iters}")
            check(np.all(lab[valid == 0] == -1),
                  f"kmeans {tag}: invalid rows not -1")
            W = X.astype(np.float64)
            if not euclid:
                nrm = np.linalg.norm(W, axis=1, keepdims=True)
                W = np.where(nrm > 0, W / np.where(nrm > 0, nrm, 1), 0)
            # The partition must be self-consistent: every valid label
            # is the argmin centroid (ties: smallest).
            Wk = W[valid == 1]
            d = ((Wk[:, None, :] - C[None, :]) ** 2).sum(-1)
            check(np.array_equal(lab[valid == 1], d.argmin(1)),
                  f"kmeans {tag}: labels != argmin of dumped centroids")
            # Local optimality: one more Lloyd step from the dumped
            # centroids leaves the partition and the inertia alone
            # (spherical centroids are means of unit rows, hence not
            # unit-norm themselves).
            _, _, C2 = kmeans_lloyd(Wk, 2, C0=C, max_iter=1)
            check(np.allclose(C2, C, atol=1e-9),
                  f"kmeans {tag}: not a Lloyd fixed point")
            inertia2 = float(((Wk - C[lab[valid == 1]]) ** 2)
                             .sum(1).sum())
            check(abs(inertia2 - inertia) <= 1e-4 * max(1.0, abs(inertia)),
                  f"kmeans {tag}: inertia {inertia} != recomputed "
                  f"{inertia2}")
            # Sanity: not catastrophically worse than the best of 30
            # random-start runs (C uses k-means++, numpy uses random).
            best = min(kmeans_lloyd(Wk, 2, np.random.default_rng(
                s))[0] for s in range(30))
            check(inertia <= best + 0.1 * max(1.0, abs(best)),
                  f"kmeans {tag}: inertia {inertia} far above best "
                  f"{best}")

    # Determinism: same seed, same dump.
    for seed in (7,):
        rc, code, _, err = run(
            ["kmeans", os.path.join(tmp, "x.bin"), str(n), str(dim), out,
             "--k", "2", "--seed", str(seed),
             "--valid", os.path.join(tmp, "v.bin")])
        check(rc == 0 and code == 0, f"kmeans seed: {err.strip()}")
        a = dump(out, "dump_centroids.bin").copy()
        la = dump(out, "dump_labels.bin", "<i4").copy()
        rc, code, _, err = run(
            ["kmeans", os.path.join(tmp, "x.bin"), str(n), str(dim), out,
             "--k", "2", "--seed", str(seed),
             "--valid", os.path.join(tmp, "v.bin")])
        check(rc == 0 and code == 0, f"kmeans seed rerun: {err.strip()}")
        check(np.array_equal(a, dump(out, "dump_centroids.bin")) and
              np.array_equal(la, dump(out, "dump_labels.bin", "<i4")),
              "kmeans: same seed not deterministic")

    # Error paths: k out of range, lambda-like garbage.
    rc, code, _, _ = run(["kmeans", os.path.join(tmp, "x.bin"), str(n),
                          str(dim), out, "--k", str(n + 1), "--seed", "1"])
    check(rc != 0 and code not in (0, None),
          "kmeans: k > nv accepted")
    rc, code, _, _ = run(["kmeans", os.path.join(tmp, "x.bin"), str(n),
                          str(dim), out, "--k", "0", "--seed", "1"])
    check(rc != 0 and code not in (0, None), "kmeans: k = 0 accepted")


def case_ridge(tmp):
    rng = np.random.default_rng(2)
    n, dim, C = 81, 5, 3
    # One well-separated block per class, labels matching the blocks.
    y = np.repeat(np.arange(C), n // C).astype(np.int32)
    cent = np.zeros((C, dim))
    cent[np.arange(C), np.arange(C)] = 3.0
    X = np.vstack([rng.normal(cent[k], 0.8, (n // C, dim))
                   for k in range(C)]).astype("<f4")
    valid = np.ones(n, np.uint8)
    valid[::9] = 0
    out = os.path.join(tmp, "rg")
    os.makedirs(out, exist_ok=True)
    X.astype("<f4").tofile(os.path.join(tmp, "x.bin"))
    y.tofile(os.path.join(tmp, "y.bin"))
    valid.tofile(os.path.join(tmp, "v.bin"))

    Xf = np.nan_to_num(X.astype("<f4")).astype(np.float64)
    for lam in (1.0, 1e-3):
        rc, code, meta, err = run(
            ["ridge", os.path.join(tmp, "x.bin"), str(n), str(dim),
             os.path.join(tmp, "y.bin"), str(lam), out,
             "--valid", os.path.join(tmp, "v.bin")])
        check(rc == 0 and code == 0, f"ridge lam {lam}: {err.strip()}")
        if rc or code != 0:
            continue
        check(int(meta[0]) == C, f"ridge lam {lam}: nclass {meta[0]}")
        w = dump(out, "dump_w.bin").reshape(C, dim + 1).astype(np.float64)
        pred = dump(out, "dump_pred.bin", "<i4")
        # The reference sees the same rows: invalid ones are skipped by
        # the fit, their prediction is -1.
        keep = valid == 1
        Wr, pr = ridge_ref(Xf[keep], y[keep], lam)
        check(rel_l2(w, Wr) < 1e-5,
              f"ridge lam {lam}: w rel_l2 {rel_l2(w, Wr)}")
        check(np.array_equal(pred[keep], pr),
              f"ridge lam {lam}: predictions differ")
        check(np.all(pred[~keep] == -1),
              f"ridge lam {lam}: invalid rows not -1")

    rc, code, _, _ = run(["ridge", os.path.join(tmp, "x.bin"), str(n),
                          str(dim), os.path.join(tmp, "y.bin"), "0.0",
                          out])
    check(rc != 0 and code not in (0, None), "ridge: lambda 0 accepted")


def case_logistic(tmp):
    rng = np.random.default_rng(3)
    n, dim, C = 90, 5, 3
    # A cleanly separable-ish problem so both solvers agree.
    mu = np.zeros((C, dim))
    mu[np.arange(C), np.arange(C)] = 2.5
    y = np.tile(np.arange(C), n // C).astype(np.int32)
    X = (mu[y] + rng.normal(0, 0.8, (n, dim))).astype("<f4")
    valid = np.ones(n, np.uint8)
    valid[::13] = 0
    out = os.path.join(tmp, "lg")
    os.makedirs(out, exist_ok=True)
    X.tofile(os.path.join(tmp, "x.bin"))
    y.tofile(os.path.join(tmp, "y.bin"))
    valid.tofile(os.path.join(tmp, "v.bin"))

    keep = valid == 1
    Xf = X[keep].astype(np.float64)
    yk = y[keep]
    lam = 1e-4

    def obj(w):
        return logi_fg_py(w, C, dim, Xf, yk, lam)

    res = minimize(lambda w: obj(w)[0], np.zeros(C * (dim + 1)),
                   jac=lambda w: obj(w)[1], method="L-BFGS-B")
    rc, code, meta, err = run(
        ["logistic", os.path.join(tmp, "x.bin"), str(n), str(dim),
         os.path.join(tmp, "y.bin"), out, "--valid",
         os.path.join(tmp, "v.bin")])
    check(rc == 0 and code == 0, f"logistic: {err.strip()}")
    if rc or code != 0:
        return None
    check(int(meta[0]) == C, f"logistic: nclass {meta[0]}")
    loss = float(meta[2])
    # On separable data the objective keeps dropping towards zero, so
    # scipy may stop anywhere above the C run: C must be no worse.
    check(loss <= res.fun + 1e-6 * max(1.0, abs(res.fun)),
          f"logistic: loss {loss} worse than scipy {res.fun}")
    w = dump(out, "dump_w.bin").reshape(C, dim + 1).astype(np.float64)
    pred = dump(out, "dump_pred.bin", "<i4")
    ref_pred = (Xf @ w[:, :dim].T + w[:, dim]).argmax(1)
    agree = float((ref_pred == (Xf @ res.x.reshape(C, dim + 1)[:, :dim].T +
                                res.x.reshape(C, dim + 1)[:, dim]
                                ).argmax(1)).mean())
    check(agree >= 0.95, f"logistic: scipy prediction agreement {agree}")
    check(np.all(pred[~keep] == -1), "logistic: invalid rows not -1")

    # lgrad: the analytic dump vs finite differences of the numpy loss.
    # The gradient is taken at a random w on the *full* row set minus
    # the invalid ones (no --valid: the plain rows).
    rng2 = np.random.default_rng(4)
    wg = (rng2.normal(size=C * (dim + 1)) * 0.3)
    wg.astype("<f4").tofile(os.path.join(tmp, "w.bin"))
    out2 = os.path.join(tmp, "lgrad")
    os.makedirs(out2, exist_ok=True)
    rc, code, meta, err = run(
        ["lgrad", os.path.join(tmp, "x.bin"), str(n), str(dim),
         os.path.join(tmp, "y.bin"), os.path.join(tmp, "w.bin"), out2,
         "--lambda", "1e-4"])
    check(rc == 0 and code == 0, f"lgrad: {err.strip()}")
    if rc or code != 0:
        return
    g = dump(out2, "dump_grad.bin", "<f8")
    w32 = wg.astype("<f4").astype(np.float64)
    Xf_all = X.astype(np.float64)  # lgrad runs without --valid
    h = 1e-6
    fd = np.empty_like(w32)
    for i in range(len(w32)):
        wp = w32.copy(); wp[i] += h
        wm = w32.copy(); wm[i] -= h
        fd[i] = (logi_fg_py(wp, C, dim, Xf_all, y, lam)[0] -
                 logi_fg_py(wm, C, dim, Xf_all, y, lam)[0]) / (2 * h)
    check(rel_l2(g, fd) < 1e-4,
          f"lgrad: rel_l2 vs FD {rel_l2(g, fd)}")


def case_knn(tmp):
    rng = np.random.default_rng(5)
    ntr, nq, dim = 50, 12, 6
    C = 4
    ytr = rng.integers(0, C, ntr).astype(np.int32)
    cent = rng.normal(0, 2.0, (C, dim))
    Xtr = (cent[ytr] + rng.normal(0, 0.7, (ntr, dim))).astype("<f4")
    Xq = rng.normal(0, 1.5, (nq, dim)).astype("<f4")
    vtr = np.ones(ntr, np.uint8); vtr[::8] = 0
    vq = np.ones(nq, np.uint8); vq[3] = 0
    Xtr[2] = 0.0  # zero-norm training row
    out = os.path.join(tmp, "knn")
    os.makedirs(out, exist_ok=True)
    Xtr.tofile(os.path.join(tmp, "xtr.bin"))
    ytr.tofile(os.path.join(tmp, "ytr.bin"))
    Xq.tofile(os.path.join(tmp, "xq.bin"))
    vtr.tofile(os.path.join(tmp, "vtr.bin"))
    vq.tofile(os.path.join(tmp, "vq.bin"))

    Xtrf = Xtr[vtr == 1].astype(np.float64)
    ytrk = ytr[vtr == 1]
    Ck = int(ytrk.max()) + 1
    for weighted, k in ((0, 5), (1, 5), (0, 1), (0, 50)):
        rc, code, meta, err = run(
            ["knn", os.path.join(tmp, "xtr.bin"), str(ntr), str(dim),
             os.path.join(tmp, "ytr.bin"), os.path.join(tmp, "xq.bin"),
             str(nq), out, "--valid", os.path.join(tmp, "vtr.bin"),
             "--validq", os.path.join(tmp, "vq.bin"), "--k", str(k)] +
            (["--weighted"] if weighted else []))
        check(rc == 0 and code == 0, f"knn w{weighted} k{k}: {err.strip()}")
        if rc or code != 0:
            continue
        ntrain_ref = int((vtr == 1).sum())
        kexp = min(k, ntrain_ref)
        check(int(meta[0]) == ntrain_ref and int(meta[1]) == kexp and
              int(meta[2]) == Ck,
              f"knn w{weighted} k{k}: meta {meta[:3]}")
        pred = dump(out, "dump_pred.bin", "<i4")
        exp = knn_ref(Xtrf, ytrk, Xq[vq == 1].astype(np.float64), kexp,
                      weighted)
        check(np.array_equal(pred[vq == 1], exp),
              f"knn w{weighted} k{k}: predictions differ")
        check(np.all(pred[vq == 0] == -1),
              f"knn w{weighted} k{k}: invalid query rows not -1")


def case_change_search_mean(tmp):
    rng = np.random.default_rng(6)
    n, dim = 30, 7
    A = rng.normal(size=(n, dim)).astype("<f4")
    B = rng.normal(size=(n, dim)).astype("<f4")
    A[4] = 0.0  # zero-norm rows -> NaN
    B[9] = 0.0
    va = np.ones(n, np.uint8); va[0] = 0
    vb = np.ones(n, np.uint8); vb[1] = 0
    out = os.path.join(tmp, "ch")
    os.makedirs(out, exist_ok=True)
    A.tofile(os.path.join(tmp, "a.bin"))
    B.tofile(os.path.join(tmp, "b.bin"))
    va.tofile(os.path.join(tmp, "va.bin"))
    vb.tofile(os.path.join(tmp, "vb.bin"))
    rc, code, _, err = run(
        ["change", os.path.join(tmp, "a.bin"), os.path.join(tmp, "b.bin"),
         str(n), str(dim), out, "--valida", os.path.join(tmp, "va.bin"),
         "--validb", os.path.join(tmp, "vb.bin")])
    check(rc == 0 and code == 0, f"change: {err.strip()}")
    if rc == 0 and code == 0:
        got = dump(out, "dump_dist.bin")
        exp = change_ref(A, B)
        exp[va == 0] = np.nan
        exp[vb == 0] = np.nan
        check(np.array_equal(np.isnan(got), np.isnan(exp)),
              "change: NaN pattern differs")
        m = ~np.isnan(exp)
        check(np.allclose(got[m], exp[m], atol=1e-5),
              f"change: values differ ({np.abs(got[m] - exp[m]).max()})")

    # search + topk
    q = rng.normal(size=dim).astype("<f4")
    q.tofile(os.path.join(tmp, "q.bin"))
    vq = np.ones(n, np.uint8); vq[2] = 0
    vq.tofile(os.path.join(tmp, "vq2.bin"))
    out = os.path.join(tmp, "se")
    os.makedirs(out, exist_ok=True)
    rc, code, meta, err = run(
        ["search", os.path.join(tmp, "q.bin"), str(dim),
         os.path.join(tmp, "a.bin"), str(n), out, "--valid",
         os.path.join(tmp, "vq2.bin"), "--topk", "4"])
    check(rc == 0 and code == 0, f"search: {err.strip()}")
    if rc == 0 and code == 0:
        sims = dump(out, "dump_sims.bin")
        exp = search_ref(q, A)
        exp[vq == 0] = np.nan
        check(np.array_equal(np.isnan(sims), np.isnan(exp)),
              "search: NaN pattern differs")
        m = ~np.isnan(exp)
        check(np.allclose(sims[m], exp[m], atol=1e-5),
              "search: values differ")
        idx = dump(out, "dump_top_idx.bin", "<i4")
        val = dump(out, "dump_top_val.bin")
        check(int(meta[0]) == 4, f"search: topk count {meta[0]}")
        order = np.lexsort((np.arange(n),
                            -np.where(np.isnan(sims), -np.inf, sims)))[:4]
        check(np.array_equal(idx, order.astype(np.int32)),
              f"search: top idx {idx} vs {order}")
        check(np.allclose(val, sims[order], atol=1e-7),
              "search: top vals differ")

    # mean with a selection mask on top of the validity mask.
    mask = np.zeros(n, np.uint8)
    mask[:20] = 1
    mask.tofile(os.path.join(tmp, "mask.bin"))
    vv = np.ones(n, np.uint8); vv[15] = 0
    vv.tofile(os.path.join(tmp, "vv.bin"))
    out = os.path.join(tmp, "mn")
    os.makedirs(out, exist_ok=True)
    rc, code, _, err = run(
        ["mean", os.path.join(tmp, "a.bin"), str(n), str(dim),
         os.path.join(tmp, "mask.bin"), out, "--valid",
         os.path.join(tmp, "vv.bin")])
    check(rc == 0 and code == 0, f"mean: {err.strip()}")
    if rc == 0 and code == 0:
        sel = (mask == 1) & (vv == 1)
        exp = A[sel].astype(np.float64).mean(0)
        got = dump(out, "dump_mean.bin")
        check(np.allclose(got, exp, atol=1e-5), "mean: values differ")

    # Overlapping validity + selection masks still leave rows.
    mask[0] = 0
    mask.tofile(os.path.join(tmp, "mask.bin"))
    vv[15] = 1
    vv[0] = 0
    vv.tofile(os.path.join(tmp, "vv.bin"))
    rc, code, _, _ = run(
        ["mean", os.path.join(tmp, "a.bin"), str(n), str(dim),
         os.path.join(tmp, "mask.bin"), out, "--valid",
         os.path.join(tmp, "vv.bin")])
    # mask[15] = 0 and vv[0] = 0 still leave rows 1..14 selected.
    check(rc == 0 and code == 0, "mean: still-selectable mask rejected")


def case_labels(tmp):
    W, H = 16, 12
    gt = [2000.0, 2.0, 0.0, 1000.0, 0.0, -3.0]
    gtf = [str(gt[0]), str(gt[1]), str(gt[3]), str(gt[5])]

    # --- Raster round-trip through GDAL (mklabels -> lraster). ---
    rng = np.random.default_rng(7)
    cls = rng.integers(0, 4, (H, W)).astype(np.int32)
    cls[0, 0] = -1  # negatives become -1
    cls[H - 1, W - 1] = -7
    exp = np.where(cls < 0, -1, cls)
    cls.astype("<i4").tofile(os.path.join(tmp, "cls.bin"))
    tif = os.path.join(tmp, "labels.tif")
    out = os.path.join(tmp, "lr")
    os.makedirs(out, exist_ok=True)
    rc, code, meta, err = run(["mklabels", tif, str(W), str(H),
                               os.path.join(tmp, "cls.bin")])
    check(rc == 0 and code == 0, f"mklabels: {err.strip()}")
    rc, code, meta, err = run(["lraster", tif, str(W), str(H), out])
    check(rc == 0 and code == 0, f"lraster: {err.strip()}")
    if rc == 0 and code == 0:
        got = dump(out, "dump_cls.bin", "<i4").reshape(H, W)
        check(np.array_equal(got, exp), "lraster: classes differ")
        check(int(meta[2]) == int(exp.max()) + 1,
              f"lraster: nclass {meta[2]}")
    # Size mismatch is an error.
    rc, code, _, _ = run(["lraster", tif, str(W + 1), str(H), out])
    check(rc != 0 and code not in (0, None), "lraster: wrong size ok")

    # --- Polygons: exact replica of the C ray cast. ---
    rect = [[2001, 999], [2015, 999], [2015, 981], [2001, 981],
            [2001, 999]]
    holed = [[2003, 997], [2025, 997], [2025, 969], [2003, 969],
             [2003, 997]]
    hole = [[2011, 993], [2019, 993], [2019, 985], [2011, 985],
            [2011, 993]]
    gj = os.path.join(tmp, "poly.geojson")
    geojson_poly(gj, [
        ({"cls": 1}, [rect]),
        ({"cls": 2}, [holed, hole]),
        ({"cls": None}, [rect]),   # null class: skipped
    ])
    out = os.path.join(tmp, "lp")
    os.makedirs(out, exist_ok=True)
    rc, code, meta, err = run(
        ["lpoly", gj, str(W), str(H), out, "--gt", *gtf,
         "--field", "cls"])
    check(rc == 0 and code == 0, f"lpoly field: {err.strip()}")
    if rc == 0 and code == 0:
        got = dump(out, "dump_cls.bin", "<i4").reshape(H, W)
        exp = rasterize([(1, [np.array(r, float) for r in [rect]])], gt,
                        W, H)
        exp2 = rasterize(
            [(2, [np.array(r, float)
                  for r in [holed, hole]])], gt, W, H)
        exp = np.where(exp2 >= 0, exp2, exp)  # feature 2 overwrites
        check(np.array_equal(got, exp),
              "lpoly field: rasterisation differs")
        check(int(meta[2]) == 3, f"lpoly field: nclass {meta[2]}")

    # Constant class: every feature paints class 3, in file order, so
    # the later rect overwrites the holed feature's hole overlap.
    rc, code, meta, err = run(
        ["lpoly", gj, str(W), str(H), out, "--gt", *gtf,
         "--class", "3"])
    check(rc == 0 and code == 0, f"lpoly class: {err.strip()}")
    if rc == 0 and code == 0:
        got = dump(out, "dump_cls.bin", "<i4").reshape(H, W)
        r1 = rasterize([(3, [np.array(r, float)
                             for r in [rect]])], gt, W, H)
        r2 = rasterize([(3, [np.array(r, float)
                             for r in [holed, hole]])], gt, W, H)
        exp = np.where(r2 >= 0, r2, r1)  # feature 3 (= rect) last
        check(np.array_equal(got, exp),
              "lpoly class: rasterisation differs")

    # Non north-up gt is rejected (gt5 must be < 0).
    rc, code, _, _ = run(["lpoly", gj, str(W), str(H), out, "--gt",
                          "2000", "2", "1000", "3"])
    check(rc != 0 and code not in (0, None), "lpoly: rotated gt ok")

    # --- Tile majority. ---
    lab = np.full((H, W), -1, np.int32)
    lab[0:6, 0:8] = 0
    lab[0:6, 4:8] = 1   # tile (0, 0): 4 vs 4 -> tie -> class 0
    lab[6:12, 0:8] = 2
    lab.tofile(os.path.join(tmp, "cls2.bin"))
    np.array([0, 8], np.int32).tofile(os.path.join(tmp, "tx.bin"))
    np.array([0, 6], np.int32).tofile(os.path.join(tmp, "ty.bin"))
    out = os.path.join(tmp, "lt")
    os.makedirs(out, exist_ok=True)
    rc, code, _, err = run(["ltiles", os.path.join(tmp, "cls2.bin"),
                            str(W), str(H), "8",
                            os.path.join(tmp, "tx.bin"),
                            os.path.join(tmp, "ty.bin"), "2", out])
    check(rc == 0 and code == 0, f"ltiles: {err.strip()}")
    if rc == 0 and code == 0:
        got = dump(out, "dump_tilecls.bin", "<i4")
        exp = majority_ref(lab, W, H, 8, [0, 8], [0, 6])
        check(np.array_equal(got, exp),
              f"ltiles: {got} vs {exp}")


def case_e2e(tmp):
    """The whole story on a synthetic 64x64 cube. The dense matrix
    cannot be replicated in Python (it comes from the OpenCL encoders),
    so the checks are structural + the label-side replication: the
    eligibility order and the split are exactly reproducible."""
    H = W = 64
    rng = np.random.default_rng(8)
    cube = rng.standard_normal((H, W, BANDS)).astype("<f4")
    cube[10:20, 5:15, :] = np.nan  # nodata block
    valid = ~np.isnan(cube).all(-1)
    nv = int(valid.sum())
    cube.tofile(os.path.join(tmp, "cube.bin"))
    out = os.path.join(tmp, "e2e")
    os.makedirs(out, exist_ok=True)

    gt = [2000.0, 2.0, 0.0, 1000.0, 0.0, -3.0]
    # A polygon over the top-left corner, in world coordinates:
    # x in [2000, 2042), y in [966, 1000] -> pixels x <= 20, y <= 10.
    poly = [[2000, 1000], [2042, 1000], [2042, 966], [2000, 966],
            [2000, 1000]]
    gj = os.path.join(tmp, "e2e.geojson")
    geojson_poly(gj, [({"cls": 5}, [poly])])

    cmd = ["e2e", SPAT_CKPT, SPEC_CKPT, os.path.join(tmp, "cube.bin"),
           str(H), str(W), out, "--poly", gj, "--field", "cls"]
    if not (os.path.exists(SPAT_CKPT) and os.path.exists(SPEC_CKPT)):
        print("SKIP: e2e (no checkpoints)")
        return
    rc, code, meta, err = run(cmd)
    check(rc == 0 and code == 0, f"e2e: {err.strip()}")
    if rc or code != 0:
        return
    m = [int(x) for x in meta]
    check(m[0] == nv, f"e2e: nv {m[0]} vs {nv}")
    check(m[1] == H and m[2] == W, f"e2e: H/W {m[1]}/{m[2]}")
    km_lab = dump(out, "dump_km_labels.bin", "<i4")
    check(len(km_lab) == nv and set(np.unique(km_lab)) <= {0, 1},
          "e2e: km labels")
    if m[4] == 0:
        check(False, "e2e: no eligible pixels")
        return
    # Replicate the label rasterisation + the eligibility order.
    lab = rasterize([(5, [np.array(poly, float)])], gt, W, H)
    order = np.flatnonzero(valid.ravel())
    y_all = lab.ravel()[order]
    elig = np.flatnonzero(y_all >= 0)  # compact-row order, as in C
    nelig = len(elig)
    check(m[4] == nelig, f"e2e: nelig {m[4]} vs {nelig}")
    hold = (np.arange(nelig) % 5) == 2
    ntest = int(hold.sum())
    check(m[6] == ntest, f"e2e: ntest {m[6]} vs {ntest}")
    yte = dump(out, "dump_testy.bin", "<i4")
    check(len(yte) == ntest and np.array_equal(yte, y_all[elig[hold]]),
          "e2e: held-out labels differ")
    for name in ("dump_pred_ridge.bin", "dump_pred_logistic.bin",
                 "dump_pred_knn.bin"):
        p = dump(out, name, "<i4")
        check(len(p) == ntest and np.all((p >= 0) & (p <= 6)),
              f"e2e: {name} out of range")


def main():
    if not os.path.exists(BIN):
        print(f"SKIP: {BIN} not built")
        return 1
    with tempfile.TemporaryDirectory(prefix="hscl_heads_") as tmp:
        for fn in (case_kmeans, case_ridge, case_logistic, case_knn,
                   case_change_search_mean, case_labels, case_e2e):
            try:
                fn(tmp)
            except Exception as e:  # noqa: BLE001
                fails.append(f"{fn.__name__}: {e}")
                print(f"FAIL: {fn.__name__}: {e}")
    if fails:
        print(f"\n{len(fails)} failure(s)")
        return 1
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())