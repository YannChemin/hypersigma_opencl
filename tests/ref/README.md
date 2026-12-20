# tests/ref: PyTorch CPU reference copies

Local copies of the HyperSIGMA model files (`~/dev/HyperSIGMA`, commit
07e9ea2, Apache-2.0), edited so the reference forward runs on CPU only
(`.cuda()` calls removed; `mmengine.dist` stubbed by the local `mmengine/`
package). The upstream tree is never edited. These files are used by the
golden-dump scripts under `tests/` and by nothing else; `hscl` never
imports them.

Copies:

- `models_mae_Spat.py`, `models_mae_Spec.py` — pretraining encoders
  (`Pretrain/`), the graph the released base checkpoints were trained with;
- `util/pos_embed.py` — `get_2d_sincos_pos_embed`, needed by
  `models_mae_Spat.py` at import time;
- (P0.3 will add the `ImageDenoising/models/hypersigma/` files.)