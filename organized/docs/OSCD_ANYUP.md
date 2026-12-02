# AnyUp feature upsampling pilot

Implementation: `code/research/oscd_anyup.py`. Run locally:

```powershell
..\.venv-grest\Scripts\python.exe scripts\oscd_anyup.py --device cpu
```

The optional CUDA mode requires a CUDA-enabled PyTorch environment. This pilot
ran locally because the previously used remote PC did not respond to SSH.

Models used:

- The existing user-supplied frozen DINOv3 ViT-B/16 checkpoint in `dinov3_vitb16`.
- Official AnyUp multi-backbone checkpoint, frozen, without optional NATTEN.
  Source repository: https://github.com/wimmerth/anyup
  Code commit: `351807a9c4287368732cc247f26c7c81c9139af4`.
  Checkpoint: https://github.com/wimmerth/anyup/releases/download/checkpoint_v2/anyup_multi_backbone.pth
  SHA256: `b6cc407da8986c7e5c9098e61f7531767a9aca8fff20a1bc6c99d488e61aac59`.

Code and weights are cached in `data/models/anyup/`, which is ignored by Git.
The upstream code includes its CC-BY-4.0 license. Cite Wimmer et al.,
*AnyUp: Universal Feature Upsampling*, ICLR 2026.

The exact 24 review crops are reused. Each RGB crop is ImageNet normalized;
DINO receives a 256x256 resize and returns 16x16 raw patch features with 768
channels. CLS/register tokens are excluded. Both dates are processed separately.
AnyUp uses the corresponding native-size normalized RGB crop as guidance and
outputs features at that crop's native pixel grid. Bilinear feature upsampling
uses the same coarse tokens as a control. Cosine distance is calculated only
after feature upsampling and per-pixel normalization.

This differs from the earlier full-scene tiled detector, which interpolated
coarse scalar cosine distances. Cropping changes the backbone's context and
effective patch footprint; this pilot does not establish a full-scene improvement.

Outputs: `data/research_outputs/oscd_anyup/`

- `dense_features/<city>_<component>.npz`: full normalized before/after feature
  maps, C,H,W, float16 storage, plus the fixed review-region mask.
- `region_embeddings.npz`: mask-pooled 768-dimensional before/after vectors
  for both upsamplers, float32; `ids` establishes the row order.
- `evidence/`: dense temporal cosine distances and fixed masks.
- `previews/`: RGB and distance-map comparisons at the same color scale.
- `report.json`, `RESULTS.md`: provenance, sanity checks and descriptive pilot AUC.

Example:

```python
import numpy as np

with np.load('data/research_outputs/oscd_anyup/dense_features/beirut_0045.npz') as data:
    before = data['before'].astype('float32')  # (768, 124, 124)
    after = data['after'].astype('float32')
    mask = data['mask']                       # (124, 124), bool
```

No detector masks are replaced, no thresholds are selected, and neither network
is trained. Native Sentinel-2 image resolution remains 10 m. Finer feature grids
are image-guided estimates, not new sensor measurements. AUC uses user-reviewed
region labels and is not semantic accuracy, pixel F1, or an independent final
benchmark. The seven uncertain cases are not scored.

Numerical checks:

```powershell
..\.venv-grest\Scripts\python.exe -m unittest discover -s scripts -p test_oscd_anyup.py
```

The inference run additionally checks official weight hashes, strict model loading,
frozen parameters, source crop hashes, output shape/finiteness, identical-input
cosine distance and constant-feature preservation through the actual AnyUp model.
