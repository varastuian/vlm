"""Fixed 24-region RemoteCLIP comparison; prepare locally, infer remotely, render locally."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
REVISION = "bf1d8a3ccf2ddbf7c875705e46373bfe542bce38"
CHECKSUMS = {
    'RN50': '11657d33a87fc197e19a7654a76a632415ebea42feb8a61025ef389f8990c0f9',
    'ViT-L-14': 'fcc2a7e21e171f4ffcb7a9c0206b8b74ac0c9eb83c67b576958b7a4ed6c8cecb',
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(folder):
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    from oscd_baseline import load_pair
    from oscd_remoteclip import PROMPTS, SUFFIX, crop_array, rgb_image
    records = json.loads((ROOT / "data/research_outputs/oscd_step4/regions.json").read_text())
    inventory = json.loads((ROOT / "data/OSCD/locations.json").read_text())
    refined = {r['id']: r for r in json.loads((ROOT / 'data/research_outputs/oscd_step4_refined/regions.json').read_text())}
    folder.mkdir(parents=True, exist_ok=True)
    selected = []
    for city in ['beirut', 'abudhabi', 'beihai', 'nantes']:
        location = next(r for r in inventory if r['city'] == city)
        assert location['official_split'] == 'train'
        before, after, _, _ = load_pair(location)
        mask = np.asarray(Image.open(ROOT / 'data/research_outputs/oscd_step3_filtered' / f'{city}_{SUFFIX}.png')) == 255
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        regions = sorted([r for r in records if r['city'] == city], key=lambda r: (-r['area_pixels'], r['component_id']))[:6]
        for source in regions:
            r = dict(source)
            stem = r['id'].replace(':', '_')
            r['files'] = {}
            for date, image in [('before', before), ('after', after)]:
                name = f'{stem}_{date}.png'
                rgb_image(crop_array(image, r['crop'])).save(folder / name)
                r['files'][date] = name
            name = f'{stem}_mask.png'
            Image.fromarray(crop_array(labels == r['component_id'], r['crop'], is_mask=True).astype('uint8') * 255).save(folder / name)
            r['files']['mask'] = name
            r['spectral_evidence'] = {d: refined[r['id']]['evidence_' + d] for d in ['before', 'after']}
            selected.append(r)
    manifest = {'selection': 'Six largest components in Beirut (training demonstration) and each of the three validation locations; no selection by ground truth or model output.', 'prompts': PROMPTS, 'regions': selected, 'official_test_evaluated': False}
    manifest['input_sha256'] = {p.name: digest(p) for p in sorted(folder.glob('*.png'))}
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Prepared {len(selected)} pairs', flush=True)


def infer(folder):
    import platform
    import numpy as np
    import open_clip
    import torch
    from PIL import Image
    manifest = json.loads((folder / 'manifest.json').read_text())
    for name, expected in manifest['input_sha256'].items():
        assert digest(folder / name) == expected, name
    assert torch.cuda.is_available()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    results = {}
    for arch in ['RN50', 'ViT-L-14']:
        path = folder.parent / 'models' / f'RemoteCLIP-{arch}.pt'
        checkpoint_hash = digest(path)
        assert checkpoint_hash == CHECKSUMS[arch], 'Checkpoint checksum mismatch'
        print(f'Loading {arch}', flush=True)
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=None)
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model = model.eval().requires_grad_(False).to('cuda')
        tokenizer = open_clip.get_tokenizer(arch)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            text = []
            for prompts in manifest['prompts'].values():
                v = torch.nn.functional.normalize(model.encode_text(tokenizer(prompts).to('cuda')).float(), dim=-1)
                text.append(torch.nn.functional.normalize(v.mean(0), dim=0))
            text = torch.stack(text)
            names = [r['files'][d] for r in manifest['regions'] for d in ['before', 'after']]
            embeddings = []
            for start_at in range(0, len(names), 8):
                x = torch.stack([preprocess(Image.open(folder / name).convert('RGB')) for name in names[start_at:start_at + 8]]).to('cuda')
                embeddings.append(torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1).cpu())
            embeddings = torch.cat(embeddings)
            scores = (embeddings.to('cuda') @ text.T).cpu().numpy()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        classes = list(manifest['prompts'])
        predictions = []
        for r, pair_scores in zip(manifest['regions'], scores.reshape(-1, 2, len(classes))):
            row = {'id': r['id']}
            for date, s in zip(['before', 'after'], pair_scores):
                order = np.argsort(-s, kind='stable')
                row[date] = {'label': classes[order[0]], 'margin': float(s[order[0]] - s[order[1]]), 'scores': dict(zip(classes, map(float, s)))}
            predictions.append(row)
        results[arch] = {'checkpoint_sha256': checkpoint_hash, 'strict_load': True, 'seconds_including_text_and_preprocessing': elapsed, 'peak_allocated_vram_bytes': torch.cuda.max_memory_allocated(), 'predictions': predictions, 'label_counts': dict(Counter(p[d]['label'] for p in predictions for d in ['before', 'after'])), 'preprocessing': str(preprocess)}
        np.savez(folder / f'embeddings_{arch}.npz', images=embeddings.numpy(), texts=text.cpu().numpy())
        del model, text, x, embeddings
        torch.cuda.empty_cache()
        print(f'Completed {arch}: {elapsed:.2f} seconds', flush=True)
    report = {'models': results, 'revision': REVISION, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'open_clip': open_clip.__version__, 'python': platform.python_version(), 'precision': 'float32; no autocast; TF32 disabled for matmul and cuDNN', 'manifest_sha256': digest(folder / 'manifest.json'), 'semantic_accuracy': None, 'official_test_evaluated': False, 'binary_masks_modified': False}
    (folder / 'comparison.json').write_text(json.dumps(report, indent=2))


def render(folder):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    m = json.loads((folder / 'manifest.json').read_text())
    report = json.loads((folder / 'comparison.json').read_text())
    comparisons = []
    max_error = 0.0
    disagreements = 0
    for r in m['regions']:
        for date in ['before', 'after']:
            predictions = {arch: next(p for p in model['predictions'] if p['id'] == r['id'])[date]
                           for arch, model in report['models'].items()}
            error = max(abs(predictions['RN50']['scores'][k] - v) for k, v in r[date]['all_cosine_similarities'].items())
            max_error = max(max_error, error)
            disagreements += predictions['RN50']['label'] != predictions['ViT-L-14']['label']
            comparisons.append({'id': r['id'], 'split': r['split'], 'date': date,
                                'RN50': predictions['RN50']['label'], 'ViT-L-14': predictions['ViT-L-14']['label'],
                                'RN50_margin': predictions['RN50']['margin'], 'ViT-L-14_margin': predictions['ViT-L-14']['margin'],
                                'region_water_fraction': r['spectral_evidence'][date]['water_fraction'],
                                'region_vegetation_fraction': r['spectral_evidence'][date]['vegetation_fraction'],
                                'verified_context_label': '', 'review_notes': ''})
    with (folder / 'review.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0])); writer.writeheader(); writer.writerows(comparisons)
    report['comparison_summary'] = {'date_crops': len(comparisons), 'label_disagreements': disagreements,
                                    'RN50_max_abs_cosine_difference_vs_original_CPU': max_error}
    assert max_error < 1e-4, 'Remote RN50 failed to reproduce the original CPU scores'
    (folder / 'comparison.json').write_text(json.dumps(report, indent=2))
    for city in ['beirut', 'abudhabi', 'beihai', 'nantes']:
        rows = [r for r in m['regions'] if r['city'] == city]
        fig, axes = plt.subplots(len(rows), 3, figsize=(13, len(rows) * 3.4), squeeze=False)
        for i, r in enumerate(rows):
            for j, date in enumerate(['before', 'after']):
                axes[i, j].imshow(Image.open(folder / r['files'][date]))
                lines = [date.capitalize()]
                for arch, tag in [('RN50', 'RN50'), ('ViT-L-14', 'ViT-L/14')]:
                    p = next(p for p in report['models'][arch]['predictions'] if p['id'] == r['id'])[date]
                    lines.append(f"{tag}: {p['label']} (margin {p['margin']:.3f})")
                axes[i, j].set_title('\n'.join(lines), fontsize=9)
            axes[i, 2].imshow(Image.open(folder / r['files']['after']))
            mask = np.asarray(Image.open(folder / r['files']['mask'])) > 0
            overlay = np.zeros((*mask.shape, 4)); overlay[mask] = (1, 0, 0, .6)
            axes[i, 2].imshow(overlay)
            axes[i, 2].set_title(f"{r['id']} / fixed change mask\n{r['area_pixels']} pixels", fontsize=10)
            for ax in axes[i]: ax.axis('off')
        fig.suptitle(f'{city}: identical crops and prompts / unverified context labels', fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(folder / f'{city}_comparison.png', dpi=130); plt.close(fig)
    r = next(r for r in m['regions'] if r['city'] == 'beirut')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    for j, date in enumerate(['before', 'after']):
        axes[j].imshow(Image.open(folder / r['files'][date]))
        labels = {arch: next(p for p in model['predictions'] if p['id'] == r['id'])[date]['label']
                  for arch, model in report['models'].items()}
        axes[j].set_title(f"{date.capitalize()}\nRN50: {labels['RN50']}\nViT-L/14: {labels['ViT-L-14']}", fontsize=11)
    axes[2].imshow(Image.open(folder / r['files']['after']))
    mask = np.asarray(Image.open(folder / r['files']['mask'])) > 0
    overlay = np.zeros((*mask.shape, 4)); overlay[mask] = (1, 0, 0, .6)
    axes[2].imshow(overlay); axes[2].set_title('Fixed change mask', fontsize=11)
    for ax in axes: ax.axis('off')
    fig.suptitle('Beirut: largest region / raw context predictions, not verified change labels', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .91)); fig.savefig(folder / 'beirut_example.png', dpi=150); plt.close(fig)
    lines = ['# RemoteCLIP RN50 versus ViT-L/14', '', m['selection'], '',
             'Both checkpoints passed their pinned SHA256 checks and strict state-dict loading. Both models ran in float32 on ' + report['gpu'] + '.', '',
             '| Model | Inference seconds (48 crops + prompts) | Peak allocated VRAM (GiB) | Low-margin labels (<0.02) |',
             '|---|---:|---:|---:|']
    for arch, model in report['models'].items():
        low = sum(p[d]['margin'] < .02 for p in model['predictions'] for d in ['before', 'after'])
        lines.append(f"| {arch} | {model['seconds_including_text_and_preprocessing']:.2f} | {model['peak_allocated_vram_bytes']/1024**3:.2f} | {low}/48 |")
    lines += ['', f'Labels differ on {disagreements}/48 date crops. These counts and uncalibrated margins do not establish which model is more accurate.', '',
              f'RN50 reproduces the original CPU cosine scores: maximum absolute difference {max_error:.8g}.', '',
              'No semantic ground truth is available for this comparison. OSCD provides binary change labels, not these land-cover/transition labels. The detection masks are unchanged; binary F1 and SOTA claims are not evaluated here.', '',
              'Review `review.csv` alongside the city comparison images. Region spectral evidence applies to the exact component, whereas CLIP labels describe its context crop.', '',
              'Remote workspace: `D:\\VLM_remoteclip_compare`. The dedicated venv shares the existing Python 3.12 CUDA PyTorch installation through system-site-packages; added packages are local to the venv. Existing base packages were not modified.', '',
              'Reproduce with `scripts/remoteclip_compare.py prepare`, transfer its inputs and checkpoints, run `infer --folder <inputs>` on the GPU host, retrieve the results and run `render` locally. Exact input and checkpoint hashes, prompts, preprocessing, library versions and timings are saved with the results. Timings exclude model loading and are single runs, not repeated benchmarks.']
    (folder / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(folder)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'infer', 'render'])
    p.add_argument('--folder', type=Path, default=ROOT / 'data/research_outputs/remoteclip_large_comparison')
    args = p.parse_args()
    globals()[args.mode](args.folder)
