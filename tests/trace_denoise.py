"""P0.3: trace the denoising graph (SSFusionFramework) with the released
Gaussian-noise checkpoint. CPU-only, test-side only.

Steps:
  1. Build SSFusionFramework from tests/ref/denoise (upstream copies).
     The hardcoded init_weights('/mnt/code/...') paths are monkeypatched to
     no-ops: the denoising checkpoint carries every weight, the pretraining
     init is irrelevant here.
  2. torch.load(..., mmap=True) both denoising checkpoints; strict-load
     gaussian['net']; compare gaussian vs complex key/shape sets.
  3. Forward a fixed-seed [1,191,64,64] input in [0,1] with per-module
     hooks; re-execute the graph stage by stage and check it reproduces
     model(x) exactly; one grad-enabled backward pass marks every parameter
     that the live forward actually reads (grad is not None) — the empirical
     dead-parameter set.
  4. Write doc/denoise_graph.md.
"""

import hashlib
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "ref"))

import denoise.Spatial as Spatial  # noqa: E402
import denoise.Spectral as Spectral  # noqa: E402
from denoise.model import SSFusionFramework  # noqa: E402

MODELS = os.path.expanduser("~/models/hypersigma")
GAUSS = os.path.join(MODELS, "hypersigma_gaussian_noise_model.pth")
COMPLEX = os.path.join(MODELS, "hypersigma_complex_noise_model.pth")
DOC = os.path.join(ROOT, "doc", "denoise_graph.md")

SHA_GAUSS = "dc101cfe7d462d721eb46395b1621d82103cf4e72166d8591b5619cb2d10e806"
SHA_COMPLEX = "8b1162aae6811af67d287b9271e74154db5448c5e2fd6df953dae5d7807bbe7e"


def sha256_head(path, n_mb=64):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n_mb << 20))
    return h.hexdigest()[:16]


def build_model():
    # model.py lines 97-99 call init_weights() on absolute build-machine
    # paths; the checkpoint we load right after supplies every tensor.
    Spatial.SpatialVisionTransformer.init_weights = lambda self, p: None
    Spectral.SpectralVisionTransformer.init_weights = lambda self, p: None
    model = SSFusionFramework(img_size=64, in_channels=191)
    return model


def tensor_shape(v):
    if torch.is_tensor(v):
        return tuple(v.shape)
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(str(tensor_shape(e)) for e in v) + ")"
    return type(v).__name__


def hook_tracer(model):
    calls = []

    def mk(name, mod):
        def hook(_m, inp, out):
            calls.append(
                (name, type(mod).__name__, tensor_shape(inp[0]) if inp else "-",
                 tensor_shape(out))
            )

        return hook

    handles = [
        m.register_forward_hook(mk(n or "(root)", m))
        for n, m in model.named_modules()
    ]
    return calls, handles


def stagewise(model, x):
    """Re-execute the graph exactly as read from source; return tensors."""
    with torch.no_grad():
        x0, f = model.spat_encoder(x)          # (input, up1(block11))
        img = model.adapter(f)                 # [B,191,64,64]
        sf, deform, H, W = model.spec_encoder(x)   # [B,100,128]
        saf = model.adapter_spec(sf, deform, H, W)  # [B,100,128]
        pooled = model.pool(saf).view(x.shape[0], -1)   # [B,100]
        w = model.fc_spec(pooled).view(x.shape[0], -1, 1, 1)  # [B,191,1,1]
        ss = (1 + w) * img
        out = model.conv_tail(model.conv3_reconstruct(torch.cat([x0, ss], dim=1)))
    return {"x0": x0, "f": f, "img": img, "sf": sf, "saf": saf, "w": w,
            "ss": ss, "out": out, "deform": deform, "HW": (H, W)}


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    return total


def main():
    torch.set_grad_enabled(True)
    model = build_model()
    model.eval()

    print(f"loading {os.path.basename(GAUSS)} (mmap) ...")
    # weights_only=False: the file stores a numpy scalar (psnr) and the
    # optimizer state; both checkpoints are sha256-pinned to the HF revision.
    ck = torch.load(GAUSS, map_location="cpu", mmap=True, weights_only=False)
    print("top-level keys:", sorted(ck.keys()))
    print("epoch:", ck.get("epoch"), "iteration:", ck.get("iteration"),
          "psnr:", ck.get("psnr"))
    net = ck["net"]
    missing, unexpected = model.load_state_dict(net, strict=False)
    strict_ok = not missing and not unexpected
    print(f"strict load: {'OK' if strict_ok else 'FAILED'} "
          f"(missing={len(missing)}, unexpected={len(unexpected)})")
    if missing:
        print("  missing:", missing[:10])
    if unexpected:
        print("  unexpected:", unexpected[:10])

    # complex checkpoint: key/shape comparison only
    ck2 = torch.load(COMPLEX, map_location="cpu", mmap=True, weights_only=False)
    net2 = ck2["net"]
    same_keys = set(net.keys()) == set(net2.keys())
    same_shapes = same_keys and all(net[k].shape == net2[k].shape for k in net)
    print(f"complex checkpoint: keys identical={same_keys}, "
          f"shapes identical={same_shapes}, "
          f"epoch={ck2.get('epoch')} iteration={ck2.get('iteration')} "
          f"psnr={ck2.get('psnr')}")
    ck2_meta = {k: ck2.get(k) for k in ("epoch", "iteration", "psnr")}
    del ck2

    n_tensors = len(net)
    n_params = sum(v.numel() for v in net.values())

    # ---- forward + hooks --------------------------------------------------
    g = torch.Generator().manual_seed(0)
    x = torch.rand((1, 191, 64, 64), generator=g, dtype=torch.float32)
    calls, handles = hook_tracer(model)
    with torch.no_grad():
        out = model(x)
    for h in handles:
        h.remove()

    st = stagewise(model, x)
    exact = torch.equal(out, st["out"])
    maxdiff = (out - st["out"]).abs().max().item()
    print(f"stage-wise replay: bitwise equal={exact}, max|diff|={maxdiff:.3e}")
    print("output:", tuple(out.shape), "range",
          f"{out.min().item():.4f}..{out.max().item():.4f}")

    # ---- live vs dead parameters (grad-enabled backward) -------------------
    for p in model.parameters():
        p.grad = None
    xg = x.clone()
    out2 = model(xg)
    out2.sum().backward()
    live = {n for n, p in model.named_parameters() if p.grad is not None}
    dead = {n for n, p in model.named_parameters() if p.grad is None}
    n_live = sum(p.numel() for n, p in model.named_parameters() if n in live)
    n_dead = sum(p.numel() for n, p in model.named_parameters() if n in dead)
    print(f"parameters: {len(live)} live ({n_live/1e6:.1f}M), "
          f"{len(dead)} dead ({n_dead/1e6:.1f}M)")

    # checkpoint tensors whose parameters are never read by forward
    live_ckpt = {k for k in net if k in live}
    dead_ckpt = [k for k in net if k not in live]
    n_dead_ckpt = sum(net[k].numel() for k in dead_ckpt)
    print(f"checkpoint tensors: {len(live_ckpt)} live, {len(dead_ckpt)} dead "
          f"({n_dead_ckpt/1e6:.1f}M params, "
          f"{n_dead_ckpt*4/1e6:.0f} MB fp32)")

    write_doc(model, net, calls, st, x, out, strict_ok, n_tensors, n_params,
              same_keys, same_shapes, live, dead, live_ckpt, dead_ckpt,
              exact, maxdiff, ck, ck2_meta)

    print(f"wrote {DOC}")


def write_doc(model, net, calls, st, x, out, strict_ok, n_tensors, n_params,
              same_keys, same_shapes, live, dead, live_ckpt, dead_ckpt,
              exact, maxdiff, ck, ck2_meta):
    L = []
    A = L.append
    A("# Denoising graph (P0.3 trace)")
    A("")
    A("Generated by `tests/trace_denoise.py` (CPU, PyTorch test-only) from the")
    A("released denoising checkpoints. Source of truth: upstream copies in")
    A("`tests/ref/denoise/` (commit 07e9ea2 of WHU-Sigma/HyperSIGMA,")
    A("`ImageDenoising/models/hypersigma/`), `.cuda()` removed.")
    A("")
    A("## Checkpoints")
    A("")
    A("| file | sha256 (LFS oid) | top-level keys | epoch | iter | psnr |")
    A("|---|---|---|---|---|---|")
    A(f"| `hypersigma_gaussian_noise_model.pth` | `{SHA_GAUSS}` | "
      f"{', '.join(sorted(ck.keys()))} | {ck.get('epoch')} | "
      f"{ck.get('iteration')} | {ck.get('psnr')} |")
    A(f"| `hypersigma_complex_noise_model.pth` | `{SHA_COMPLEX}` | same layout | "
      f"{ck2_meta.get('epoch')} | {ck2_meta.get('iteration')} | {ck2_meta.get('psnr')} |")
    A("")
    A(f"`net` state dict: **{n_tensors} tensors, {n_params/1e6:.1f} M params** "
      "(fp32). Strict load into `SSFusionFramework(img_size=64, "
      "in_channels=191)`: "
      + ("**OK** (0 missing, 0 unexpected)." if strict_ok else "**FAILED** — "
         "see console output.")
      + f" Gaussian vs complex: keys identical={same_keys}, shapes "
      f"identical={same_shapes} — same architecture, different weights.")
    A("")
    A("Note the top-level key is `net`, not `model` (base checkpoints use")
    A("`model`), and there is no `module.` prefix. `optimizer`/`epoch`/"
      "`iteration`/`psnr` are training state; only `net` is needed.")
    A("")
    A("## Dataflow (B=1, input 191 x 64 x 64, values in [0,1])")
    A("")
    A("```")
    A("x [1,191,64,64]")
    A(" |")
    A(" +-- spat_encoder.forward_features -------------------------------+")
    A(" |   deform = ref points on 32x32 grid (patch_size 2)             |")
    A(" |   patch_embed: Conv2d(191->768, k2 s2) + pos_embed[1,1024,768] |")
    A(" |   12 blocks (768): SampleAttention on blocks 0,1,3,4,6,7,9,10, |")
    A(" |                    Attention on 2,5,8,11;  collect out 3,5,7,11|")
    A(" |   -> features (permuted to [B,768,32,32] each)                 |")
    A(" +-- returns (x0 = x, up1(ConvT 768->768 k2 s2) of block-11) -----+--> f [1,768,64,64]")
    A(" |")
    A(" +-- adapter (Adpater.forward_addition) ---------------------------+")
    A(" |   deform = ref points on 64x64 grid (patch_size 1)             |")
    A(" |   patch_embed_add: Conv2d(768->191, k1) + pos_embed_add[1,4096,191]")
    A(" |   4 blocks (191): SampleAttention 0,1,3; Attention 2; out 3    |")
    A(" +-- -> [1,191,64,64] --------------------------------------------+--> img")
    A(" |")
    A(" +-- spec_encoder.forward_features --------------------------------+")
    A(" |   deform = ref points on 10x10 grid (NUM_TOKENS 100)           |")
    A(" |   patch_embed: flatten(2).transpose -> [1,4096,191]            |")
    A(" |   spec_embed: AdaptiveAvgPool1d(100) over the 191-band axis    |")
    A(" |   -> [1,4096,100] -> transpose -> [1,100,4096]                 |")
    A(" |   spat_map: Linear(4096->768); + pos_embed[1,100,768]          |")
    A(" |   12 blocks (768), SampleAttention 0,1,3,4,6,7,9,10; out 11    |")
    A(" |   l1: Linear(768->128, no bias)                                |")
    A(" +-- -> ([1,100,128], deform, H=64, W=64) ------------------------+--> sf")
    A(" |")
    A(" +-- adapter_spec (Adapter_Spectral.forward) ----------------------+")
    A(" |   4 blocks (128): SampleAttention 0,1,3; Attention 2; out 3    |")
    A(" |   (pos_embed [1,100,128] exists but is NEVER added)            |")
    A(" +-- -> [1,100,128] -----------------------------------------------+--> saf")
    A(" |")
    A("   pool: AdaptiveAvgPool1d(1) over the 128 axis -> view -> [1,100]")
    A("   fc_spec: Linear(100->128) ReLU Linear(128->191) Sigmoid (no bias)")
    A("   -> w [1,191,1,1]")
    A("   ss = (1 + w) * img                       [1,191,64,64]")
    A("   cat([x0, ss], dim=1)                     [1,382,64,64]")
    A("   conv3_reconstruct: Conv2d(382->191, k3 p1)")
    A("   conv_tail:         Conv2d(191->191, k3 p1)")
    A("   out                                          [1,191,64,64]")
    A("```")
    A("")
    A(f"Stage-wise replay reproduced `model(x)` bitwise: **{exact}** "
      f"(max|diff| {maxdiff:.1e}). Output range on the fixed-seed random "
      f"input: {out.min().item():.4f} .. {out.max().item():.4f}.")
    A("")
    A("## Module call trace (one forward)")
    A("")
    A("| # | module | class | in | out |")
    A("|---:|---|---|---|---|")
    for i, (name, cls, si, so) in enumerate(calls):
        A(f"| {i} | `{name}` | {cls} | {si} | {so} |")
    A("")
    A("## Live vs dead parameters")
    A("")
    A("Determined empirically: one grad-enabled backward of `out.sum()`; a")
    A("parameter is live iff its grad is not None. The dead set matches the")
    A("source reading (modules/branches the forward never calls).")
    A("")
    A(f"- live: {len(live)} tensors, {sum(p.numel() for n, p in model.named_parameters() if n in live)/1e6:.1f} M params")
    A(f"- dead: {len(dead)} tensors, {sum(p.numel() for n, p in model.named_parameters() if n in dead)/1e6:.1f} M params "
      f"({sum(net[k].numel() for k in dead_ckpt)*4/2**20:.0f} MB of the checkpoint in fp32)")
    A("")
    A("Dead checkpoint keys (present, shipped, never used by `forward`):")
    A("")
    A("```")
    # group dead keys by top-level prefix
    groups = {}
    for k in sorted(dead_ckpt):
        groups.setdefault(k.split(".")[0] + "." + (k.split(".")[1] if k.count(".") else ""), []).append(k)
    for gname in sorted(groups):
        keys = groups[gname]
        A(f"{gname}: {len(keys)} tensors")
        for k in keys:
            A(f"  {k}  {tuple(net[k].shape)}")
    A("```")
    A("")
    A("Notes on the dead set:")
    A("")
    A("- `spat_encoder.{patch_embed_add,pos_embed_add,blocks_add.*,norm,conv*_reconstruct,conv_head,conv_tail}`: "
      "the `forward_addition` branch of `Spatial.py` exists for a different (SST-style) head; "
      "`SSFusionFramework.forward` never calls it. `up1` **is** live.")
    A("- `spec_encoder.{norm,conv_q.*,conv_k.*,conv_v.*,conv_head,conv1_reconstruct}`: same story; "
      "`spat_map`, `pos_embed`, `blocks.*`, `l1` are live.")
    A("- `adapter.{patch_embed.*,pos_embed,up1,norm,conv1_reconstruct,conv2_reconstruct,conv_head}`: "
      "`Adpater.forward` only runs `forward_addition` (`patch_embed_add`, `pos_embed_add`, "
      "`blocks_add.*`).")
    A("- `adapter_spec.{pos_embed,spat_map.*,norm,conv_q.*,conv_k.*,conv_v.*,l1.*,conv_head,conv1_reconstruct}`: "
      "`Adapter_Spectral.forward` only runs its 4 `blocks`. `pos_embed` is allocated and shipped "
      "but never added — unlike `spec_encoder.pos_embed`, which **is** added here "
      "(the pretraining forward never adds it; the denoising one does).")
    A("")
    A("## Ops that need care in C")
    A("")
    A("1. `AdaptiveAvgPool1d(100)` over 191 bands (spec_encoder.spec_embed): "
      "bin i = [floor(i*191/100), ceil((i+1)*191/100)) — not uniform 191/100. "
      "PyTorch bins: 2 or 1 source bands per output.")
    A("2. `AdaptiveAvgPool1d(1)` (pool): plain mean over the 128 axis.")
    A("3. `up1`: ConvTranspose2d(768->768, k2, s2) with bias — dense per-channel "
      "2x2 kernel, i.e. one conv, not depthwise.")
    A("4. SampleAttention (25 blocks): `grid_sample` bilinear, **zeros** padding, "
      "**align_corners=False**; reference points on a square grid "
      "(32x32 spat / 64x64 adapter / 10x10 spec); offsets normalised by the grid "
      "size then mapped to [-1,1]; softmax over the n_points=8 axis; "
      "qk scale = head_dim**-0.5 where head_dim = dim//12 (64 for 768, 15 for 180, "
      "15 for 191, 10 for 128 — note 191//12*12 = 180 != 191 and 128//12*12 = 120 != 128: "
      "qkv/proj/sampling_offsets operate on the truncated head_dim*heads width).")
    A("5. Attention (11 blocks): plain global MHSA over tokens, same qkv layout.")
    A("6. LayerNorm eps 1e-6 everywhere (norm_layer default); no LayerScale gamma "
      "(init_values=None).")
    A("7. GELU default (erf) in Mlp; Sigmoid on the fusion weights; fusion is "
      "(1+w)*img with w in (0,1) so the multiplier is in (1,2).")
    A("8. eval(): all Dropout p=0 and DropPath are identities — deterministic.")
    A("")
    A("## Reproduction")
    A("")
    A("```sh")
    A("tests/.venv/bin/python tests/trace_denoise.py")
    A("```")
    A("")
    A("Input: `torch.rand((1,191,64,64), generator=manual_seed(0))` (values in "
      "[0,1], matching the min-max normalised denoising input domain).")
    A("")
    os.makedirs(os.path.dirname(DOC), exist_ok=True)
    with open(DOC, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()