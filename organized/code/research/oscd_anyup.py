"""Frozen DINOv3 + official AnyUp multi-backbone feature upsampling pilot.

Uses the exact 24 review crops. Compares feature upsampling before temporal
cosine distance; never upsamples a scalar change map in place of features.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import rankdata

from oscd_dinov3 import check_model_files, load_backbone

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'data/research_outputs/remoteclip_large_comparison'
OUT = ROOT / 'data/research_outputs/oscd_anyup'
REPO_COMMIT = '351807a9c4287368732cc247f26c7c81c9139af4'
WEIGHT_SHA = 'b6cc407da8986c7e5c9098e61f7531767a9aca8fff20a1bc6c99d488e61aac59'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def normalized_image(image, device):
    import torch
    x = torch.from_numpy(np.asarray(image.convert('RGB')).copy()).permute(2, 0, 1).float()[None].to(device) / 255
    return (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor([.229, .224, .225])[None, :, None, None]


def patch_features(model, image):
    import torch.nn.functional as F
    pixels = F.interpolate(image, (256, 256), mode='bilinear', align_corners=False)
    tokens = model(pixel_values=pixels).last_hidden_state[:, 1 + model.config.num_register_tokens:]
    assert tokens.shape == (1, 256, 768)
    return tokens.permute(0, 2, 1).reshape(1, 768, 16, 16)


def cosine_map(before, after):
    import torch
    import torch.nn.functional as F
    if before.shape != after.shape or before.ndim != 4:
        raise ValueError('Matching B,C,H,W features required')
    return (1 - (F.normalize(before, dim=1) * F.normalize(after, dim=1)).sum(1)).clamp(0, 2)


def region_pool(features, mask):
    import torch
    import torch.nn.functional as F
    if tuple(features.shape[-2:]) != mask.shape or not mask.any():
        raise ValueError('Nonempty mask matching features required')
    selection = torch.from_numpy(mask.copy()).to(features.device)
    return F.normalize(F.normalize(features, dim=1)[0, :, selection].mean(-1), dim=0)


def auc(labels, values):
    labels, values = np.asarray(labels), np.asarray(values)
    positive = labels == 1
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if not n1 or not n0:
        return None
    return float((rankdata(values)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def picture(region, maps, mask, destination):
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
    for ax, date in zip(axes[:2], ['before', 'after']):
        ax.imshow(Image.open(INPUT / region['files'][date])); ax.set_title(date.capitalize())
    for ax, method in zip(axes[2:4], ['bilinear_features', 'anyup_features']):
        ax.imshow(maps[method], cmap='magma', vmin=0, vmax=.6)
        ax.contour(mask.astype(float), levels=[.5], colors=['cyan'], linewidths=.5)
        ax.set_title(method.replace('_', ' ') + '\ncosine distance (0–0.6)')
    axes[4].imshow(Image.open(INPUT / region['files']['after']))
    overlay = np.zeros((*mask.shape, 4)); overlay[mask] = (1, 0, 0, .6)
    axes[4].imshow(overlay); axes[4].set_title('Fixed review region')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(region['id'] + ': same coarse DINO features; two upsamplers', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .91)); fig.savefig(destination, dpi=140); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4); torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    source = ROOT / 'data/models/anyup/source'
    checkpoint = ROOT / 'data/models/anyup/anyup_multi_backbone.pth'
    assert sha(checkpoint) == WEIGHT_SHA
    sys.path.insert(0, str(source))
    from anyup.model import AnyUp
    upsampler = AnyUp(use_natten=False)
    upsampler.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    upsampler = upsampler.eval().requires_grad_(False).to(args.device)
    model_dir = ROOT / 'data/models/dinov3_vitb16'
    check_model_files(model_dir)
    assert sha(model_dir / 'model.safetensors') == '9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b'
    backbone = load_backbone(model_dir, args.device)
    assert not any(p.requires_grad for p in backbone.parameters())
    assert not any(p.requires_grad for p in upsampler.parameters())
    manifest = json.loads((INPUT / 'manifest.json').read_text())
    audit = json.loads((ROOT / 'data/research_outputs/vegetation_audit/report.json').read_text())
    labels = {r['id']: r for r in audit['regions']}
    regions = manifest['regions'][:args.limit] if args.limit else manifest['regions']
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ['dense_features', 'evidence', 'previews']:
        (OUT / name).mkdir(exist_ok=True)
    provenance = {'repo': 'https://github.com/wimmerth/anyup', 'repo_commit': REPO_COMMIT,
                  'variant': 'multi_backbone', 'use_natten': False, 'checkpoint_sha256': WEIGHT_SHA,
                  'source_sha256': {str(p.relative_to(source)): sha(p) for p in sorted((source / 'anyup').rglob('*.py'))},
                  'dino_checkpoint_sha256': sha(model_dir / 'model.safetensors'),
                  'code_sha256': sha(Path(__file__)), 'manifest_sha256': sha(INPUT / 'manifest.json'),
                  'torch': torch.__version__, 'device': args.device,
                  'backbone_frozen': True, 'upsampler_frozen': True,
                  'guidance': 'Exact review RGB PNG, native crop dimensions, ImageNet normalization',
                  'dino_input': 'Same crop resized bilinearly to 256x256; 16x16 raw last-layer patch tokens; no CLS/registers',
                  'dense_feature_storage': 'Normalized AnyUp outputs as float16 C,H,W, both dates; computed float32',
                  'comparison': 'Bilinear features versus AnyUp features; cosine distance computed AFTER upsampling',
                  'q_chunk_size': 1024, 'native_resolution_m': 10,
                  'no_spatial_superresolution_claim': True}
    records = []
    start = time.perf_counter()
    pooled = defaultdict(list)
    identity_error = None
    for n, region in enumerate(regions, 1):
        rid = region['id']; stem = rid.replace(':', '_')
        assert region['city'] in ['beirut', 'abudhabi', 'beihai', 'nantes']
        for filename in region['files'].values():
            assert sha(INPUT / filename) == manifest['input_sha256'][filename]
        mask = np.asarray(Image.open(INPUT / region['files']['mask'])) > 0
        assert int(mask.sum()) == region['area_pixels']
        maps, features, coarse = {}, {}, []
        with torch.inference_mode():
            for date in ['before', 'after']:
                guidance = normalized_image(Image.open(INPUT / region['files'][date]), args.device)
                low = patch_features(backbone, guidance)
                coarse.append(low)
                features['bilinear_features_' + date] = F.interpolate(low, mask.shape, mode='bilinear', align_corners=False)
                features['anyup_features_' + date] = upsampler(guidance, low, q_chunk_size=1024)
                assert tuple(features['anyup_features_' + date].shape) == (1, 768, *mask.shape)
                assert torch.isfinite(features['anyup_features_' + date]).all()
                if identity_error is None:
                    repeat = upsampler(guidance, low, q_chunk_size=1024)
                    identity_error = float(cosine_map(features['anyup_features_' + date], repeat).abs().max())
                    assert identity_error < 2e-6
                    constant = torch.ones_like(low)
                    constant_out = upsampler(guidance, constant, q_chunk_size=1024)
                    assert torch.max(torch.abs(constant_out - 1)) < 2e-5, 'Constant-feature preservation failed'
            row = {'id': rid, 'city': region['city'], 'split': region['split'], 'review': labels[rid]['review'],
                   'native_shape': list(mask.shape), 'coarse_shape': [16, 16], 'channels': 768}
            for method in ['bilinear_features', 'anyup_features']:
                b, a = [features[method + '_' + date] for date in ['before', 'after']]
                maps[method] = cosine_map(b, a)[0].cpu().numpy()
                row[method + '_mean_distance'] = float(maps[method][mask].mean())
                row[method + '_median_distance'] = float(np.median(maps[method][mask]))
                for date, feature in [('before', b), ('after', a)]:
                    pooled[method + '_' + date].append(region_pool(feature, mask).cpu().numpy())
                row[method + '_pooled_distance'] = float(1 - np.dot(pooled[method + '_before'][-1], pooled[method + '_after'][-1]))
            np.savez_compressed(OUT / 'dense_features' / f'{stem}.npz',
                before=F.normalize(features['anyup_features_before'], dim=1)[0].cpu().numpy().astype('float16'),
                after=F.normalize(features['anyup_features_after'], dim=1)[0].cpu().numpy().astype('float16'), mask=mask)
        np.savez_compressed(OUT / 'evidence' / f'{stem}.npz', mask=mask, **maps)
        picture(region, maps, mask, OUT / 'previews' / f'{stem}.png')
        records.append(row)
        (OUT / 'progress.json').write_text(json.dumps({'completed': len(records), 'regions': records}, indent=2))
        del features, coarse
        print(f'{n}/{len(regions)} {rid}: 16x16x768 -> {mask.shape[0]}x{mask.shape[1]}x768', flush=True)
    np.savez_compressed(OUT / 'region_embeddings.npz', ids=np.array([r['id'] for r in records]), **{k: np.stack(v) for k, v in pooled.items()})
    descriptive = {}
    for subset in ['all_reviewed', 'original_validation']:
        selected = [r for r in records if r['review'] != 'uncertain' and (subset == 'all_reviewed' or r['split'] == 'validation')]
        y = [r['review'] == 'confirmed_change' for r in selected]
        descriptive[subset] = {'pairs': len(selected), 'target_changes': sum(y), 'vegetation_color': len(y) - sum(y),
            'auc': {method: auc(y, [r[method + '_mean_distance'] for r in selected]) for method in ['bilinear_features', 'anyup_features']}}
    report = {'status': 'completed' if len(records) == 24 else 'partial pilot', 'provenance': provenance,
              'elapsed_seconds': time.perf_counter() - start, 'identical_input_max_distance': identity_error,
              'regions': records, 'descriptive_distance_auc': descriptive, 'official_test_evaluated': False,
              'production_masks_changed': False, 'semantic_accuracy': None,
              'limitations': ['Native Sentinel-2 resolution remains 10 m. Dense features are estimates guided by RGB.',
                             'Only 24 preselected region crops; coarse features extracted per crop differ from the earlier full-scene tiled features.',
                             'Controlled bilinear baseline upsamples FEATURES before cosine; it differs from the old scalar-map interpolation baseline.',
                             'RGB guidance can follow vegetation color or shadows as well as structural edges; semantic discrimination is not guaranteed.',
                             'AUC is descriptive on 17 reviewed regions (11 from original validation), not a trained classifier or independent final benchmark.',
                             'No per-pixel semantic truth, full-scene F1 evaluation, or SOTA claim. No change threshold selected.']}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    lines = ['# AnyUp + frozen DINOv3 pilot', '',
             f'Processed {len(records)} region pairs on {args.device}. Official multi-backbone AnyUp checkpoint, strict loading; both networks frozen.', '',
             'DINO produces 768-channel 16x16 patch features from each 256x256 crop input. AnyUp uses the native review RGB crop to estimate a dense feature map at the original crop dimensions. Both dates are processed independently.', '',
             'Bilinear feature upsampling uses the identical coarse tokens. Both methods normalize the dense feature vectors and then compute temporal cosine distance. The source detector masks are unchanged.', '',
             '| Reviewed subset | Pairs | Bilinear mean-distance AUC | AnyUp mean-distance AUC |', '|---|---:|---:|---:|']
    for name, stats in descriptive.items():
        lines.append(f"| {name} | {stats['pairs']} | {stats['auc']['bilinear_features']} | {stats['auc']['anyup_features']} |")
    lines += ['', 'AUC measures ranking of user-confirmed target changes above user-marked vegetation-color changes. It is descriptive, not a semantic accuracy result or an independent benchmark. Uncertain cases are excluded.', '',
              '## Saved outputs', '',
              '- dense_features/: normalized full 768-channel AnyUp features for before/after at each native crop grid, float16 storage.',
              '- region_embeddings.npz: 768-dimensional mask-pooled vectors for both dates and both upsamplers, float32.',
              '- evidence/: before/after cosine-distance maps for each upsampler and the fixed region mask.',
              '- previews/: before/after RGB and comparable distance maps with fixed color scale.', '',
              f'Identical-input test maximum distance: {identity_error:.8g}; constant-feature preservation passed.', '',
              'Native imagery remains 10 m. Denser features do not establish finer sensor resolution or improved change interpretation. Cropped features differ from the earlier tiled detector, so this pilot does not replace its binary F1 benchmark.', '',
              'Official source: https://github.com/wimmerth/anyup ; pinned code and checkpoint hashes in report.json. CC-BY-4.0, Wimmer et al., AnyUp: Universal Feature Upsampling, ICLR 2026.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(descriptive, indent=2), flush=True)


if __name__ == '__main__':
    main()
