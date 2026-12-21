#!/usr/bin/env python3
# MODULE: tests/reference.py
# AUTHOR(S): Yann Chemin
# PURPOSE: PyTorch CPU reference for the hscl port (TODO.md P0): inspect the
#          released HyperSIGMA checkpoints (P0.2) and write the golden dumps
#          the C kernels and encoders are validated against (P0.4). Test-only:
#          nothing here ships in libhscl, the hscl command or the Python
#          module; PyTorch is used under tests/ and nowhere else.
# SPDX-License-Identifier: Unlicense
"""PyTorch CPU reference harness (TODO.md P0).

Usage (from the repository root):

    tests/.venv/bin/python tests/reference.py inspect   # P0.2 -> doc/checkpoints.md
    tests/.venv/bin/python tests/reference.py golden    # P0.4 -> tests/golden/*.npy

The model files it imports live in tests/ref/: CPU-only copies of the
HyperSIGMA pretraining sources with mmengine stubbed (tests/ref/README.md),
plus the denoising sources in tests/ref/denoise/ (P0.3) and the expeSiteAlpha window
extractor tests/ref/expeSiteAlpha_extract.py (runs inside a GRASS session).
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
REF = REPO / "tests" / "ref"
GOLDEN = REPO / "tests" / "golden"
DOC = REPO / "doc"
MODELS = Path(os.environ.get("HSCL_MODELS", str(Path.home() / "models" / "hypersigma")))

SPAT_FILE = "spat-vit-base-ultra-checkpoint-1599.pth"
SPEC_FILE = "spec-vit-base-ultra-checkpoint-1599.pth"
GAUSS_FILE = "hypersigma_gaussian_noise_model.pth"

# Pinned HF revision e0567395fbdfddbae994695baf5fc73358a1ec3c; sha256 of the
# base files verified in doc/checkpoints.md, of the denoising files at
# download time (both re-verified by tools/pthshapes.py key scans).
SHA256 = {
    SPAT_FILE: "df6584e8124a9916687a21193bad0516439c97ed712ba7a854e1843d3d5fabc7",
    SPEC_FILE: "662845ed9669c9fc8f39b18b19a10dff61792a9c8700b6bfea439815f7c86d6f",
    GAUSS_FILE: "dc101cfe7d462d721eb46395b1621d82103cf4e72166d8591b5619cb2d10e806",
    "hypersigma_complex_noise_model.pth":
        "8b1162aae6811af67d287b9271e74154db5448c5e2fd6df953dae5d7807bbe7e",
}

# expeSiteAlpha golden window (TODO.md P0.4): the only fully-valid bright spot found
# by the scatter probe; see doc/denoise_graph.md and the P0.4 note in TODO.md.
expeSiteAlpha_MAP = "mosaic_final"
expeSiteAlpha_X0, expeSiteAlpha_Y0, expeSiteAlpha_WH = 4235, 5098, 64
expeSiteAlpha_HYPER_JSON = Path.home() / "grassdata/expeSiteAlpha_drone/PERMANENT/grid3/mosaic_final/hyper.json"

# Pretraining arguments verified from the checkpoints themselves (TODO.md
# 2.1); the factories below only read these three.
IMAGE_SIZE = 64
IN_CHANNELS = 100
NUM_TOKENS = 100


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_checkpoint(name: str):
    """Load a torch zip checkpoint on CPU. weights_only=False because the
    files hold an argparse.Namespace (args) and a GradScaler besides tensors;
    they come from the pinned HF revision, see doc/checkpoints.md."""
    import torch

    path = MODELS / name
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return path, ck


def strip_prefixes(sd: dict) -> dict:
    """Strip 'module.' and keep 'encoder.' keys, as the authors' loaders do
    (models_mae_Spec.init_weights)."""
    if not sd:
        return sd
    if next(iter(sd)).startswith("module."):
        sd = {k[len("module.") :]: v for k, v in sd.items()}
    keys = sorted(sd)
    if keys and keys[0].startswith("encoder"):
        sd = {k.replace("encoder.", ""): v for k, v in sd.items() if k.startswith("encoder.")}
    return sd


def tensor_rows(sd: dict):
    rows = []
    for k in sd:
        v = sd[k]
        if hasattr(v, "shape"):
            rows.append((k, tuple(v.shape), str(v.dtype), v.numel()))
        else:
            rows.append((k, "-", type(v).__name__, 0))
    return rows


def md_table(rows) -> list:
    out = ["| key | shape | dtype | params |", "|---|---|---|---:|"]
    for k, shape, dtype, n in rows:
        out.append(f"| `{k}` | {shape} | {dtype} | {n:,} |" if n else f"| `{k}` | {shape} | {dtype} | |")
    return out


def build_models():
    """Instantiate the pretraining encoders exactly as the factories do."""
    sys.path.insert(0, str(REF))
    from models_mae_Spat import spat_mae_b
    from models_mae_Spec import spec_mae_b

    args = SimpleNamespace(image_size=IMAGE_SIZE, use_ckpt="False", num_tokens=NUM_TOKENS)
    return spat_mae_b(args, inchannels=IN_CHANNELS), spec_mae_b(args, inchannels=IN_CHANNELS)


def try_load(model, sd: dict):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return sorted(missing), sorted(unexpected)


def cmd_inspect(_args) -> int:
    import torch

    spat_model, spec_model = build_models()
    lines = [
        "# HyperSIGMA base checkpoints, inspected",
        "",
        f"Generated by `tests/reference.py inspect` on {torch.__version__} "
        "(PyTorch CPU reference, TODO.md P0.2).",
        "",
        "Weights: [WHU-Sigma/HyperSIGMA](https://huggingface.co/WHU-Sigma/HyperSIGMA), "
        "revision `e0567395fbdfddbae994695baf5fc73358a1ec3c`, apache-2.0.",
        "",
    ]
    findings = []

    for kind, fname, model in (("spatial", SPAT_FILE, spat_model), ("spectral", SPEC_FILE, spec_model)):
        path, ck = load_checkpoint(fname)
        size = path.stat().st_size
        digest = sha256(path)
        lines += [
            f"## {kind.capitalize()} encoder: `{fname}`",
            "",
            f"- size {size:,} bytes, sha256 `{digest}`",
            f"- top-level keys: {sorted(ck.keys())}",
        ]
        if "epoch" in ck:
            lines.append(f"- epoch {ck['epoch']}")
        a = ck.get("args")
        if a is not None:
            vars_a = {k: v for k, v in vars(a).items()} if not isinstance(a, dict) else a
            interesting = {
                k: vars_a.get(k)
                for k in (
                    "image_size",
                    "in_channels",
                    "patch_size",
                    "mask_ratio",
                    "norm_pix_loss",
                    "data_band",
                    "data",
                    "num_tokens",
                    "spec_patch_size",
                )
                if k in vars_a
            }
            lines.append(f"- args (selected): {interesting}")
            findings.append((kind, "args", interesting))

        sd = strip_prefixes(ck["model"])
        rows = tensor_rows(sd)
        total = sum(n for _, _, _, n in rows)
        lines += [
            f"- `model` tensors: {len(rows)}, {total:,} parameters",
            "",
            *md_table(rows),
            "",
        ]

        # Load into the pretraining graph (tests/ref copies).
        missing, unexpected = try_load(model, sd)
        lines += [
            f"- `load_state_dict` into the pretraining encoder: "
            f"**{'strict OK' if not missing and not unexpected else 'MISMATCH'}**",
        ]
        if missing:
            lines.append(f"  - missing in checkpoint: {missing}")
        if unexpected:
            lines.append(f"  - unexpected (not in the pretraining graph): {unexpected}")
            findings.append((kind, "unexpected_keys", unexpected))
        lines.append("")

        # The questions TODO.md 2.2/2.3 mark *to verify*.
        if kind == "spatial":
            checks = {
                "patch_embed.proj.weight": (768, 100, 8, 8),
                "pos_embed": (1, 64, 768),
                "blocks.0.attn.qkv.weight": (2304, 768),
                "blocks.0.attn.qkv.bias": (2304,),
                "blocks.0.attn.proj.weight": (768, 768),
                "blocks.0.mlp.fc1.weight": (3072, 768),
                "blocks.0.mlp.fc2.weight": (768, 3072),
                "norm.weight": (768,),
                "mask_token": (1, 1, 512),
                "decoder_pred.weight": (6400, 512),
            }
            n_blocks = sum(1 for k in sd if k.startswith("blocks.") and k.endswith("norm1.weight"))
            n_decoder_blocks = sum(1 for k in sd if k.startswith("decoder_blocks.") and k.endswith("norm1.weight"))
            gamma = [k for k in sd if "gamma" in k]
            fpn = sorted(k for k in sd if k.startswith("fpn"))
            lines.append(f"- blocks: {n_blocks}, decoder_blocks: {n_decoder_blocks}")
            lines.append(f"- LayerScale gamma keys: {gamma if gamma else 'none (init_values=None, as expected)'}")
            lines.append(f"- fpn keys (fine-tuning heads only): {fpn if fpn else 'none'}")
            findings.append(("spatial", "blocks/decoder_blocks/gamma/fpn", (n_blocks, n_decoder_blocks, gamma, fpn)))
        else:
            checks = {
                "spat_map.weight": (768, 4096),
                "spat_map.bias": (768,),
                "pos_embed": None,  # the open question: (1, 100, 768) or (1, 101, 768)?
                "blocks.0.attn.qkv.weight": (2304, 768),
                "norm.weight": (768,),
                "mask_token": (1, 1, 512),
                "decoder_pred.weight": (4096, 512),
            }
            n_blocks = sum(1 for k in sd if k.startswith("blocks.") and k.endswith("norm1.weight"))
            gamma = [k for k in sd if "gamma" in k]
            pe = sd.get("pos_embed")
            pe_shape = tuple(pe.shape) if pe is not None else None
            lines.append(f"- blocks: {n_blocks}")
            lines.append(f"- LayerScale gamma keys: {gamma if gamma else 'none'}")
            lines.append(f"- **pos_embed shape: {pe_shape}** (TODO.md 2.3 asked 100 or 101 rows)")
            findings.append(("spectral", "pos_embed", pe_shape))
            if pe_shape and pe_shape[1] == 101:
                lines.append(
                    "- The fine-tuning loader drops the first token (`num_extra_tokens = 1`); "
                    "the pretraining forward never adds pos_embed at all, so for part A the "
                    "table can keep or drop it — recorded here, decision in doc/input_domain.md."
                )
        lines.append("- shape checks against TODO.md section 2:")
        for k, want in checks.items():
            if want is None:
                continue
            got = tuple(sd[k].shape) if k in sd and hasattr(sd[k], "shape") else None
            ok = "OK" if got == want else f"MISMATCH (got {got})"
            lines.append(f"  - `{k}` {want}: {ok}")
            findings.append((kind, k, (got, want)))
        lines.append("")

    # Summary of the structural findings.
    lines.append("## Findings")
    lines.append("")
    for kind, what, val in findings:
        if what in ("args",):
            continue
        lines.append(f"- {kind} / {what}: {val}")
    lines.append("")

    DOC.mkdir(exist_ok=True)
    out = DOC / "checkpoints.md"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")

    # Console summary of the decisive items.
    for kind, fname in (("spatial", SPAT_FILE), ("spectral", SPEC_FILE)):
        _, ck = load_checkpoint(fname)
        sd = strip_prefixes(ck["model"])
        print(f"\n== {kind} {fname}: {len(sd)} tensors, epoch={ck.get('epoch')}")
        if kind == "spectral" and "pos_embed" in sd:
            print(f"   pos_embed shape = {tuple(sd['pos_embed'].shape)}")
        if "spat_map.weight" in sd:
            print(f"   spat_map.weight = {tuple(sd['spat_map.weight'].shape)}")
    return 0


def _save_np(save: dict, name: str, arr, **meta):
    """One golden .npy + its manifest entry."""
    import numpy as np

    arr = np.ascontiguousarray(arr.detach().cpu().numpy() if hasattr(arr, "detach") else arr)
    path = GOLDEN / name
    np.save(path, arr)
    save[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype),
                  "bytes": int(path.stat().st_size), **meta}
    print(f"  {name}: {tuple(arr.shape)} {arr.dtype}")


def _load_denoise(torch):
    """SSFusionFramework with the gaussian checkpoint, init_weights patched.

    Returns (model, DSpatial, run_stages). `run_stages` is the stage-wise
    replay from trace_denoise.py (P0.3), identical to SSFusionFramework.
    forward() on the same input; kept explicit because the C port must
    implement the stages anyway.
    """
    import denoise.Spatial as DSpatial
    import denoise.Spectral as DSpectral
    from denoise.model import SSFusionFramework

    # model.py:97-99 loads from absolute build-machine paths; the denoising
    # checkpoint carries every tensor (verified strict in P0.3).
    DSpatial.SpatialVisionTransformer.init_weights = lambda self, p: None
    DSpectral.SpectralVisionTransformer.init_weights = lambda self, p: None
    model = SSFusionFramework(img_size=IMAGE_SIZE, in_channels=191)
    path, ck = load_checkpoint(GAUSS_FILE)
    missing, unexpected = model.load_state_dict(ck["net"], strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    model.eval()

    # Stage-wise replay (trace_denoise.py order): spat -> adapter -> spec ->
    # adapter_spec -> pool -> fc_spec -> w -> ss -> concat -> conv3 -> tail.
    # NOT model.forward(): SSFusionFramework.forward runs its own spatial
    # branch with different preprocessing (raw input, no tile min-max).
    def run_stages(den, x):
        x0, f = den.spat_encoder(x)
        img = den.adapter(f)
        sf, deform2, H, W = den.spec_encoder(x)
        saf = den.adapter_spec(sf, deform2, H, W)
        w = den.fc_spec(den.pool(saf).view(1, -1)).view(1, -1, 1, 1)
        ss = (1 + w) * img
        out = den.conv_tail(den.conv3_reconstruct(torch.cat([x0, ss], dim=1)))
        return x0, img, sf, saf, w, ss, out

    return model, DSpatial, run_stages


def _expeSiteAlpha_full_window(refresh: bool) -> Path:
    """Full 64x64x408 window as fp32 NaN-filled npy, outside the repo.

    Extracted through `grass --exec tests/ref/expeSiteAlpha_extract.py` (r3.what
    flags=z; the only read path that works with GRASS 8.6 grid3 maps —
    verified bitwise against an independent probe extraction, 18 Dec 2026).
    """
    cache = Path(os.environ.get("HSCL_CACHE", str(Path.home() / ".cache" / "hscl")))
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"expeSiteAlpha_{expeSiteAlpha_MAP}_x{expeSiteAlpha_X0}_y{expeSiteAlpha_Y0}_{expeSiteAlpha_WH}x{expeSiteAlpha_WH}.npy"
    if out.exists() and not refresh:
        return out
    import subprocess

    script = REF / "expeSiteAlpha_extract.py"
    # grass resolves a relative location against the cwd -> absolute path
    loc = os.environ.get("HSCL_GRASS_LOCATION",
                         str(Path.home() / "grassdata/expeSiteAlpha_drone/PERMANENT"))
    cmd = ["grass", loc, "--exec", "python3", str(script),
           expeSiteAlpha_MAP, str(expeSiteAlpha_X0), str(expeSiteAlpha_Y0), str(expeSiteAlpha_WH), str(expeSiteAlpha_WH), str(out)]
    print("  extracting:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(f"expeSiteAlpha_extract failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
    print(" ", r.stdout.strip().splitlines()[-1])
    return out


def cmd_golden(args) -> int:
    """P0.4: write tests/golden/*.npy + manifest.json (fixed seeds, fp32).

    Encoder inference bypasses random_masking (it reorders tokens even at
    mask_ratio=0) and neither pretraining forward adds pos_embed
    (doc/checkpoints.md); the re-runs below mirror forward_encoder minus
    masking, exactly.
    """
    import json

    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    GOLDEN.mkdir(exist_ok=True)
    save: dict = {}
    manifest = {
        "generated_by": "tests/reference.py golden",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "seeds": {"rand_input": 1, "sa_input": 2},
        "checkpoints_sha256": dict(SHA256),
        "notes": [
            "encoder re-runs = patch_embed -> blocks -> norm; random_masking "
            "bypassed (it argsort-shuffles tokens even at mask_ratio=0)",
            "neither pretraining forward adds pos_embed (verified P0.2); "
            "the denoising spec_encoder DOES add its pos_embed (P0.3)",
            "expeSiteAlpha values are surface reflectance x 10000 (hyper.json); "
            "expeSiteAlpha_win*.npy store reflectance (raw/10000), float32",
            "denoise_in = tile min-max of expeSiteAlpha_win191 to [0,1] (the model's "
            "input domain; upstream normalises over the whole cube)",
        ],
        "files": save,
    }

    # ---- A. random tile through both pretraining encoders -----------------
    print("encoders ...")
    spat_model, spec_model = build_models()
    for model, fname in ((spat_model, SPAT_FILE), (spec_model, SPEC_FILE)):
        _, ck = load_checkpoint(fname)
        missing, unexpected = try_load(model, strip_prefixes(ck["model"]))
        assert not missing, (fname, missing[:5])
        unexpected = [k for k in unexpected if not k.startswith("fpn")]
        assert not unexpected, (fname, unexpected[:5])
        model.eval()

    g = torch.Generator().manual_seed(1)
    x_rand = torch.rand((1, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE), generator=g)
    _save_np(save, "rand_input.npy", x_rand, source="torch.rand seed 1",
             domain="[0,1] float32, shared by both encoders")

    with torch.no_grad():
        x, (Hp, Wp) = spat_model.patch_embed(x_rand)
        _save_np(save, "spat_patch.npy", x, source="patch_embed output",
                 grid=[Hp, Wp], tokens=x.shape[1])
        for i, blk in enumerate(spat_model.blocks):
            x = blk(x, Hp, Wp)
            _save_np(save, f"spat_block{i:02d}.npy", x, source=f"spatial block {i} output")
        spat_tokens = spat_model.norm(x)
        _save_np(save, "spat_tokens.npy", spat_tokens, source="spatial norm output (encoder features)")

        s = spec_model.patch_embed(x_rand)
        _save_np(save, "spec_flat.npy", s, source="spectral patch_embed output (flatten+transpose)")
        s = spec_model.spec_embed(s)
        s = s.transpose(1, 2)
        s = spec_model.spat_map(s)
        _save_np(save, "spec_map.npy", s, source="spectral spat_map output (pre-block tokens)")
        for i, blk in enumerate(spec_model.blocks):
            s = blk(s, IMAGE_SIZE, IMAGE_SIZE)
            _save_np(save, f"spec_block{i:02d}.npy", s, source=f"spectral block {i} output")
        spec_tokens = spec_model.norm(s)
        _save_np(save, "spec_tokens.npy", spec_tokens, source="spectral norm output (encoder features)")

    # ---- B. one SampleAttention block (denoising spatial encoder, block 0)
    print("SampleAttention block ...")
    import torch.nn.functional as F

    den, DSpatial, run_stages = _load_denoise(torch)
    blk0 = den.spat_encoder.blocks[0]
    assert type(blk0.attn).__name__ == "SampleAttention"
    g2 = torch.Generator().manual_seed(2)
    x_sa = torch.rand((1, 1024, 768), generator=g2)
    dummy = torch.zeros((1, 191, IMAGE_SIZE, IMAGE_SIZE))
    deform = DSpatial.deform_inputs_func(dummy, 2)  # 32x32 reference grid

    # grid_sample receives one sampling_locations grid per head; the two
    # calls of the block (attn-only, then full) repeat the same sequence ->
    # 4 entries. Layout [4=2 calls x (k,v), B*heads, N, P, 2]; entries 0-1
    # are the attn-only call, 2-3 the full block (identical grids). The C
    # port needs the [B*heads, N, P, 2] view; calls 0 and 2 suffice.
    grids = []
    orig_grid_sample = F.grid_sample

    def spy(inp, grid, *a, **k):  # grid_sample(input, grid, ...)
        grids.append(grid.detach().clone())
        return orig_grid_sample(inp, grid, *a, **k)

    F.grid_sample = spy
    try:
        with torch.no_grad():
            attn_in = blk0.norm1(x_sa)
            attn_out = blk0.attn(attn_in, 32, 32, deform)
            block_out = blk0(x_sa, 32, 32, deform)
    finally:
        F.grid_sample = orig_grid_sample
    assert len(grids) == 4, len(grids)
    assert grids[0].shape == (12, 1024, 8, 2), grids[0].shape  # B*H, N, P, 2
    assert torch.equal(grids[0], grids[1]) and torch.equal(grids[0], grids[2])

    _save_np(save, "sa_input.npy", x_sa, source="SampleAttention block input, torch.rand seed 2")
    _save_np(save, "sa_attn_in.npy", attn_in, source="norm1(x) = attention input")
    _save_np(save, "sa_attn_out.npy", attn_out, source="SampleAttention output (attn only)")
    _save_np(save, "sa_block_out.npy", block_out, source="full block output (residual + MLP)")
    _save_np(save, "sa_grids.npy", torch.stack(grids[:2]),
             source="sampling_locations passed to grid_sample (bilinear, zeros, "
                    "align_corners=False); [2=(k,v) of one attn call, B*H=12, "
                    "N=1024, P=8, 2]; full-block call uses the same grids")
    manifest["sample_attention"] = {
        "block": "spat_encoder.blocks.0", "grid": [32, 32], "n_points": 8,
        "heads": 12, "head_dim": 64, "qkv_width": 2304,
    }

    # ---- C. real expeSiteAlpha window ----------------------------------------------
    win191_path = win100_path = None
    try:
        full_path = _expeSiteAlpha_full_window(args.refresh)
        full = np.load(full_path)  # (64, 64, 408) float32, NaN = NULL
        assert not np.isnan(full).any(), "golden window has NULL voxels — pick another spot"
        hyper = json.loads(expeSiteAlpha_HYPER_JSON.read_text())
        wl = hyper["bands"]["wavelength"]
        nb = len(wl)
        idx191 = np.round(np.linspace(0, nb - 1, 191)).astype(int)
        idx100 = np.round(np.linspace(0, nb - 1, 100)).astype(int)
        refl = full / 10000.0  # hyper.json: stored values are reflectance x 10000
        win191 = torch.from_numpy(np.ascontiguousarray(refl[..., idx191]))
        win100 = torch.from_numpy(np.ascontiguousarray(refl[..., idx100]))
        _save_np(save, "expeSiteAlpha_win191.npy", win191,
                 source=f"{expeSiteAlpha_MAP}@PERMANENT x{expeSiteAlpha_X0} y{expeSiteAlpha_Y0} 64x64, "
                        f"evenly spaced 191 of {nb} bands, reflectance (raw/10000)")
        _save_np(save, "expeSiteAlpha_win100.npy", win100,
                 source=f"{expeSiteAlpha_MAP}@PERMANENT x{expeSiteAlpha_X0} y{expeSiteAlpha_Y0} 64x64, "
                        f"evenly spaced 100 of {nb} bands, reflectance (raw/10000)")
        manifest["expeSiteAlpha"] = {
            "map": f"{expeSiteAlpha_MAP}@PERMANENT", "location": "expeSiteAlpha_drone",
            "x0": expeSiteAlpha_X0, "y0": expeSiteAlpha_Y0, "w": expeSiteAlpha_WH, "h": expeSiteAlpha_WH,
            "bands_total": nb,
            "wavelength_nm": [wl[i] for i in idx100],
            "wavelength_nm_191": [wl[i] for i in idx191],
            "band_indices_100": idx100.tolist(),
            "band_indices_191": idx191.tolist(),
            "sensor": hyper.get("sensor"),
            "read_path": "grass --exec tests/ref/expeSiteAlpha_extract.py (r3.what flags=z)",
            "full_window_cache": str(full_path),
            "scaling": "reflectance = stored/10000 (hyper.json)",
        }
        win191_path = win191

        # ---- C2. expeSiteAlpha encoder goldens at the P0.5 default (18 Dec 2026):
        # reflectance scaling, 400-1390 nm window resampled to the 100
        # encoder channels (doc/input_domain.md decision). Same inference
        # path as section A: patch_embed -> blocks -> norm, no masking.
        wl_a = np.asarray(wl)
        sel = np.where((wl_a >= 400) & (wl_a <= 1390))[0]
        idx400 = np.unique(np.round(np.linspace(sel[0], sel[-1], 100)).astype(int))
        assert len(idx400) == 100, len(idx400)
        win400 = torch.from_numpy(np.ascontiguousarray(refl[..., idx400]))
        x_in = win400.permute(2, 0, 1)[None]  # [1, 100, 64, 64]
        _save_np(save, "expeSiteAlpha400_input.npy", x_in,
                 source=f"{expeSiteAlpha_MAP} window, 400-1390 nm -> 100 bands, "
                        "reflectance (raw/10000); P0.5 default --scale")
        with torch.no_grad():
            x, (Hp, Wp) = spat_model.patch_embed(x_in)
            _save_np(save, "expeSiteAlpha400_spat_patch.npy", x,
                     source="spatial patch_embed output", grid=[Hp, Wp])
            for i, blk in enumerate(spat_model.blocks):
                x = blk(x, Hp, Wp)
                _save_np(save, f"expeSiteAlpha400_spat_block{i:02d}.npy", x,
                         source=f"spatial block {i} output on expeSiteAlpha 400-1390 window")
            _save_np(save, "expeSiteAlpha400_spat_tokens.npy", spat_model.norm(x),
                     source="spatial norm output (encoder features), expeSiteAlpha window")
            s = spec_model.patch_embed(x_in)
            _save_np(save, "expeSiteAlpha400_spec_flat.npy", s,
                     source="spectral patch_embed output (flatten+transpose)")
            s = spec_model.spec_embed(s).transpose(1, 2)
            s = spec_model.spat_map(s)
            _save_np(save, "expeSiteAlpha400_spec_map.npy", s,
                     source="spectral spat_map output (pre-block tokens)")
            for i, blk in enumerate(spec_model.blocks):
                s = blk(s, IMAGE_SIZE, IMAGE_SIZE)
                _save_np(save, f"expeSiteAlpha400_spec_block{i:02d}.npy", s,
                         source=f"spectral block {i} output on expeSiteAlpha 400-1390 window")
            _save_np(save, "expeSiteAlpha400_spec_tokens.npy", spec_model.norm(s),
                     source="spectral norm output (encoder features), expeSiteAlpha window")
        manifest["expeSiteAlpha_400_1390"] = {
            "band_indices_100": idx400.tolist(),
            "wavelength_nm": [wl[i] for i in idx400],
            "scaling": "reflectance = stored/10000; P0.5 default --scale "
                       "(doc/input_domain.md, decided 18 Dec 2026)",
        }
    except Exception as e:  # GRASS missing/broken: keep A+B, say so loudly
        print(f"WARNING: expeSiteAlpha window skipped ({e}); "
              "denoise goldens not written", file=sys.stderr)

    # ---- D. full denoising forward (gaussian) ------------------------------
    if win191_path is not None:
        print("denoise forward ...")
        v = win191_path.numpy()
        vmin, vmax = float(v.min()), float(v.max())
        xn = (v - vmin) / (vmax - vmin)
        x_den = torch.from_numpy(np.ascontiguousarray(xn.transpose(2, 0, 1)))[None]
        _save_np(save, "denoise_in.npy", x_den,
                 source=f"expeSiteAlpha_win191 tile min-max ({vmin:.6f}..{vmax:.6f}) to [0,1]")
        with torch.no_grad():
            x0, img, sf, saf, w, ss, out = run_stages(den, x_den)
            # cross-check against the framework's own forward (P0.3 verified
            # the stage replay matches it bitwise on random input)
            out_fwd = den(x_den)
            assert torch.equal(out, out_fwd), "stage replay diverged from forward()"
        _save_np(save, "denoise_stage_img.npy", img, source="adapter output [1,191,64,64]")
        _save_np(save, "denoise_stage_sf.npy", sf, source="spec_encoder l1 output [1,100,128]")
        _save_np(save, "denoise_stage_saf.npy", saf, source="adapter_spec output [1,100,128]")
        _save_np(save, "denoise_stage_w.npy", w, source="fusion sigmoid weights [1,191,1,1]")
        _save_np(save, "denoise_stage_ss.npy", ss, source="(1+w)*img [1,191,64,64]")
        _save_np(save, "denoise_out.npy", out, source="full SSFusionFramework forward (gaussian ckpt)")
        manifest["denoise"] = {"checkpoint": GAUSS_FILE, "input_min": vmin, "input_max": vmax}

    (GOLDEN / "manifest.json").write_text(json.dumps(manifest, indent=1))
    total = sum(f["bytes"] for f in save.values())
    print(f"wrote {len(save)} files + manifest.json to {GOLDEN} ({total/1e6:.1f} MB)")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect", help="P0.2: dump keys/shapes of both base checkpoints to doc/checkpoints.md")
    g = sub.add_parser("golden", help="P0.4: write tests/golden/*.npy + manifest.json")
    g.add_argument("--refresh", action="store_true",
                   help="re-extract the expeSiteAlpha window even if cached")
    args = p.parse_args()
    if args.cmd == "inspect":
        return cmd_inspect(args)
    if args.cmd == "golden":
        return cmd_golden(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())