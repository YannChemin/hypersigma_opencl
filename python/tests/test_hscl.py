"""pytest suite for the hscl Python module (P9).

Run:  tests/.venv/bin/python -m pytest python/tests/ -q   (build/ must exist)

The host-head tests (k-means, probes, change, similarity, top-k), the
writers and the cube plumbing need no OpenCL device and no checkpoints.
The encoder and denoising tests compare against the golden dumps in
tests/golden/ with the fp32 tolerances of tests/test_spat.py and
tests/test_denoise.py, and skip when the device or the pinned
checkpoints are unavailable.

SPDX-License-Identifier: Unlicense
"""

import json
import os

import numpy as np
import pytest

import hscl

GOLDEN = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "golden")


def rel_l2(got, exp):
    e = np.linalg.norm(np.asarray(got) - np.asarray(exp))
    n = np.linalg.norm(np.asarray(exp))
    return float(e / n) if n > 0 else float(e)


def min_cos_rows(a, b):
    """Minimum row-wise cosine of two [n, d] arrays."""
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    return float(np.min(num / den))


# ----------------------------------------------------------------------
# No device, no checkpoints.


def test_version_and_abi():
    assert hscl.version()
    assert hscl.abi_version() == 1


def test_list_devices():
    text = hscl.list_devices()
    assert isinstance(text, str)


def test_models_dir_and_weights_status():
    d = hscl.default_models_dir()
    assert d and os.path.isdir(d)
    for v in ("spat", "spec", "denoise-gaussian", "denoise-complex"):
        assert hscl.weights_status(v) in ("missing", "present", "unconverted")
    with pytest.raises(ValueError):
        hscl.weights_status("bogus")


def test_bad_enums():
    with pytest.raises(ValueError):
        hscl.Context(profile="bogus")
    with pytest.raises(ValueError):
        hscl.Context(precision="bogus")
    with pytest.raises(hscl.Error):
        hscl.fetch("bogus-variant")


def test_npy_roundtrip(tmp_path):
    a = np.random.default_rng(1).normal(size=(3, 5, 7)).astype(np.float32)
    p = str(tmp_path / "rt.npy")
    hscl.write_npy(p, a)
    b, dims = hscl.read_npy(p)
    assert dims == (3, 5, 7)
    assert b.dtype == np.float32
    np.testing.assert_array_equal(a, b)


def test_cube_from_array_and_prepare():
    rng = np.random.default_rng(2)
    hwc = rng.random((8, 6, 4)).astype(np.float32) * 10000.0
    with hscl.Cube.from_array(hwc) as cube:
        assert (cube.width, cube.height, cube.bands) == (6, 8, 4)
        assert cube.source == "array"
        np.testing.assert_array_equal(cube.array, hwc)
        # HWC is adopted: the view aliases the caller's buffer.
        orig = float(hwc[0, 0, 0])
        cube.array[0, 0, 0] = -123.0
        assert hwc[0, 0, 0] == -123.0
        hwc[0, 0, 0] = orig
        # Reflectance scaling: / 10000, no bounds.
        with cube.prepare(scale="reflectance") as prep:
            assert prep.scale == "reflectance"
            assert prep.bounds is None
            np.testing.assert_allclose(prep.cube.array, hwc / 10000.0,
                                       rtol=1e-6)
        # Min-max: the prepped data lands in [0, 1]; the bounds kept
        # are the input-domain ones (denoise() undoes with them).
        with cube.prepare(scale="minmax") as prep:
            assert prep.scale == "minmax"
            vmin, vmax = prep.bounds
            np.testing.assert_allclose(vmin, hwc.min(), rtol=1e-6)
            np.testing.assert_allclose(vmax, hwc.max(), rtol=1e-6)
            assert prep.cube.array.min() >= 0.0
            assert prep.cube.array.max() <= 1.0
    # CHW is transposed into a fresh copy.
    chw = np.transpose(hwc, (2, 0, 1))
    with hscl.Cube.from_array(chw, layout="chw",
                              wavelengths=np.arange(4, dtype=np.float32) * 10) as c2:
        assert (c2.width, c2.height, c2.bands) == (6, 8, 4)
        np.testing.assert_array_equal(c2.array, hwc)
        wl = c2.wavelengths
        assert wl is not None and wl.shape == (4,)
        np.testing.assert_allclose(wl, np.arange(4) * 10)


def test_geotiff_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    hwc = rng.normal(size=(16, 12, 3)).astype(np.float32)
    geo = {
        "has_georef": True,
        "north": 1000.0,
        "south": 984.0,
        "east": 1012.0,
        "west": 1000.0,
        "ew_res": 1.0,
        "ns_res": 1.0,
        "top": 3.0,
        "bottom": 0.0,
        "tb_res": 1.0,
        "proj": 0,
        "zone": 0,
    }
    p = str(tmp_path / "rt.tif")
    hscl.write_geotiff(p, hwc, geo=geo, source="hscl pytest")
    with hscl.Cube.read(p) as cube:
        assert (cube.width, cube.height, cube.bands) == (12, 16, 3)
        np.testing.assert_allclose(cube.array, hwc, rtol=1e-6)
        g = cube.geo
        assert g["has_georef"]
        np.testing.assert_allclose(g["north"], 1000.0)
        np.testing.assert_allclose(g["ew_res"], 1.0)
    # A label raster reads back as class ids.
    lab = (np.arange(12 * 16).reshape(16, 12) % 3).astype(np.float32)
    lp = str(tmp_path / "labels.tif")
    hscl.write_geotiff(lp, lab[:, :, None], geo=geo)
    with hscl.labels_raster(lp) as labels:
        assert labels.nclass == 3
        np.testing.assert_array_equal(labels.cls, lab.astype(np.int32))
        # Per-tile majority over two 8x8 tiles.
        tiles = hscl.labels_to_tiles(labels, 4, 8, [0, 8, 0, 8], [0, 0, 8, 8])
        assert tiles.shape == (4,)
        assert set(np.unique(tiles)) <= {0, 1, 2}


def test_kmeans():
    rng = np.random.default_rng(4)
    # Two well-separated blobs on the unit sphere.
    c0 = np.array([1.0, 0.0, 0.0])
    c1 = np.array([0.0, 1.0, 0.0])
    X = np.vstack([
        c0 + 0.05 * rng.normal(size=(30, 3)),
        c1 + 0.05 * rng.normal(size=(30, 3)),
    ]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    truth = np.array([0] * 30 + [1] * 30)
    with hscl.kmeans(X, k=2, seed=7) as km:
        assert km.n == 60 and km.k == 2 and km.dim == 3
        labels = km.labels.copy()  # the view dies with the result
        assert labels.shape == (60,)
        # The two clusters must match the blobs (up to a swap).
        same = np.mean(labels[:30] == labels[30:])
        assert same in (0.0, 1.0)
        assert km.centroids.shape == (2, 3)
        assert km.inertia >= 0.0
    # Deterministic: same seed, same labels.
    with hscl.kmeans(X, k=2, seed=7) as km2:
        np.testing.assert_array_equal(km2.labels, labels)


def test_probe():
    rng = np.random.default_rng(5)
    dim = 16
    # Four classes on orthogonal directions, tight around them.
    bases = np.eye(4, dim)
    y = np.repeat(np.arange(4), 10)
    X = (bases[y] + 0.05 * rng.normal(size=(40, dim))).astype(np.float32)
    valid = np.ones(40, np.uint8)
    for method in ("ridge", "knn", "logistic"):
        with hscl.Probe(X, y, valid=valid, method=method) as probe:
            assert probe.nclass == 4
            pred = probe.predict(X, valid=valid)
            assert np.mean(pred == y) >= 0.9, method
    # Invalid rows predict -1.
    valid[0] = 0
    with hscl.Probe(X, y, valid=valid, method="ridge") as probe:
        assert probe.predict(X, valid=valid)[0] == -1


def test_change_similarity_topk():
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], np.float32)
    B = A.copy()
    chg = hscl.change(A, B)
    np.testing.assert_allclose(chg, 0.0, atol=1e-6)
    B2 = A.copy()
    B2[1] = [1.0, 0.0]
    chg = hscl.change(A, B2)
    np.testing.assert_allclose(chg[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(chg[1], 1.0, atol=1e-6)  # orthogonal
    np.testing.assert_allclose(chg[2], 0.0, atol=1e-6)  # unchanged
    # Invalid rows are NaN.
    chg = hscl.change(A, B2, valid=np.array([1, 0, 1], np.uint8))
    assert np.isnan(chg[1])
    # Similarity + top-k.
    db = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], np.float32)
    sims = hscl.similarity(np.array([1.0, 0.0], np.float32), db)
    np.testing.assert_allclose(sims[0], 1.0, atol=1e-6)
    idx, val = hscl.topk(sims, 3)
    assert idx[0] == 0 and val[0] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(val) <= 1e-6)  # descending
    # A 2-D query stacks rows.
    out = hscl.similarity(np.array([[1.0, 0.0], [0.0, 1.0]], np.float32), db)
    assert out.shape == (2, 3)


# ----------------------------------------------------------------------
# Device and checkpoint gated.


@pytest.fixture(scope="session")
def ctx():
    try:
        c = hscl.Context(metamonitor=False)
    except hscl.Error as exc:
        pytest.skip(f"no OpenCL device: {exc}")
    yield c
    c.close()


def _model_or_skip(ctx, kind):
    if hscl.weights_status(kind) != "present":
        pytest.skip(f"the {kind} checkpoint is not present")
    return hscl.Model(ctx, kind)


@pytest.fixture(scope="session")
def spat(ctx):
    m = _model_or_skip(ctx, "spat")
    yield m
    m.close()


@pytest.fixture(scope="session")
def spec(ctx):
    m = _model_or_skip(ctx, "spec")
    yield m
    m.close()


@pytest.fixture(scope="session")
def dn(ctx):
    m = _model_or_skip(ctx, "denoise-gaussian")
    yield m
    m.close()


def test_context_props(ctx):
    assert ctx.device_name
    assert ctx.platform_name
    assert ctx.profile in hscl.PROFILES
    assert ctx.profile_reason


def test_model_info(spat, spec, dn):
    i = spat.info
    assert i["kind"] == "spat" and i["width"] == 768 and i["bands"] == 100
    assert i["tokens"] == 64
    assert spat.checkpoint.endswith(".pth")
    i = spec.info
    assert i["kind"] == "spec" and i["tokens"] == 100
    i = dn.info
    assert i["kind"] == "denoise-gaussian" and i["bands"] == 191
    assert i["tokens"] == 1024
    # The fusion kind is P14: refused.
    with pytest.raises(hscl.Error):
        hscl.Model(spat.ctx, "fusion")


def test_features_golden(spat, spec):
    inp = os.path.join(GOLDEN, "expeSiteAlpha400_input.npy")
    if not os.path.exists(inp):
        pytest.skip("golden expeSiteAlpha400_input.npy missing")
    nchw = np.load(inp)  # [1, 100, 64, 64]
    cube = hscl.Cube.from_array(nchw[0], layout="chw")
    prep = cube.prepare(scale="none")
    f = hscl.features(spat, spec, prep)
    try:
        assert f.ntiles == 1
        assert f.int("dim") == 768
        st = f.tensor("spat_tokens")
        sp = f.tensor("spec_tokens")
        fu = f.tensor("fused")
        tv = f.tensor("tile_valid")
        assert st.shape == (1, 64, 768)
        assert sp.shape == (1, 100, 768)
        assert fu.shape == (1, 1536)
        assert tv is not None and tv[0] == 1
        exp = np.load(os.path.join(GOLDEN, "expeSiteAlpha400_spat_tokens.npy"))
        rl = rel_l2(st, exp)
        assert rl <= 5e-4, f"spat tokens rel L2 {rl:.3e}"
        assert min_cos_rows(st.reshape(-1, 768), exp.reshape(-1, 768)) >= 0.9999
        exp = np.load(os.path.join(GOLDEN, "expeSiteAlpha400_spec_tokens.npy"))
        rl = rel_l2(sp, exp)
        assert rl <= 5e-4, f"spec tokens rel L2 {rl:.3e}"
        assert min_cos_rows(sp.reshape(-1, 768), exp.reshape(-1, 768)) >= 0.9999
    finally:
        f.close()
        prep.close()
        cube.close()


def test_features_pca_and_json(spat, spec, tmp_path):
    inp = os.path.join(GOLDEN, "expeSiteAlpha400_input.npy")
    if not os.path.exists(inp):
        pytest.skip("golden expeSiteAlpha400_input.npy missing")
    # PCA needs at least 2 tiles: tile the golden input sideways.
    chw = np.load(inp)[0]  # [100, 64, 64]
    two = np.concatenate([chw, chw], axis=2)  # [100, 64, 128]
    cube = hscl.Cube.from_array(two, layout="chw")
    prep = cube.prepare(scale="none")
    f = hscl.features(spat, spec, prep, pca_k=8)
    try:
        assert f.ntiles == 2
        pc = f.tensor("pca_components")
        mean = f.tensor("pca_mean")
        ev = f.tensor("pca_ev")
        dense = f.tensor("dense")
        assert pc is not None and pc.shape == (1, 768)  # k clamped to n-1
        assert mean.shape == (768,) and ev.shape == (1,)
        assert dense.shape == (64, 128, 1)
        jp = str(tmp_path / "index.json")
        f.write_json(jp)
        with open(jp) as fh:
            j = json.load(fh)
        assert j["ntiles"] == 2 and j["tile"] == 64
        assert "spat_tokens" in j["shapes"]
    finally:
        f.close()
        prep.close()
        cube.close()


def test_denoise_golden(dn):
    inp = os.path.join(GOLDEN, "denoise_in.npy")
    if not os.path.exists(inp):
        pytest.skip("golden denoise_in.npy missing")
    clean = np.load(inp)[0]  # [191, 64, 64], min-maxed to [0, 1]
    cube = hscl.Cube.from_array(clean, layout="chw")
    prep = cube.prepare(scale="none")
    out = hscl.denoise(dn, prep)
    clean_hwc = cube.array.copy()  # [64, 64, 191], before the cube dies
    try:
        got = np.transpose(out.array, (2, 0, 1))  # [191, 64, 64] CHW
        exp = np.load(os.path.join(GOLDEN, "denoise_out.npy"))[0]
        rl = rel_l2(got, exp)
        assert rl <= 5e-4, f"denoise out rel L2 {rl:.3e}"
    finally:
        out.close()
        prep.close()
        cube.close()
    # Min-max scale + undo: a cube rescaled to another domain denoises
    # back into that domain (the recorded bounds are undone).
    scaled = clean_hwc * 3.0 + 7.0  # [H, W, B] in [7, 10]
    with hscl.Cube.from_array(scaled) as c2:
        with c2.prepare(scale="minmax") as p2:
            out2 = hscl.denoise(dn, p2)
            try:
                got2 = np.transpose(out2.array, (2, 0, 1))
                exp2 = np.load(os.path.join(GOLDEN, "denoise_out.npy"))[0]
                exp2 = exp2 * 3.0 + 7.0  # the golden in the input domain
                rl = rel_l2(got2, exp2)
                assert rl <= 5e-4, f"denoise minmax-undo rel L2 {rl:.3e}"
            finally:
                out2.close()


def test_denoise_to_native(dn, tmp_path):
    inp = os.path.join(GOLDEN, "denoise_in.npy")
    if not os.path.exists(inp):
        pytest.skip("golden denoise_in.npy missing")
    cube = hscl.Cube.from_array(np.load(inp)[0], layout="chw")
    prep = cube.prepare(scale="none")
    tgt = np.array([450.0, 550.0, 650.0, 750.0, 850.0], np.float32)
    out = hscl.denoise(dn, prep, tgt_wl=tgt)
    try:
        assert out.bands == 5
        assert np.isfinite(out.array).all()
    finally:
        out.close()
        prep.close()
        cube.close()