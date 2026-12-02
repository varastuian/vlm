"""Diagnostic vegetation-filter trial on cached development masks, not a production update."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from oscd_baseline import ROOT, DATA, aggregate, counts, load_pair, metrics
from oscd_dinov3 import development_records, write_csv
from oscd_nuisance_filter import FilterRules, persistent_masks, apply_exclusion, removal_counts
from oscd_remoteclip import SUFFIX, crop_array, rgb_image

OUT = ROOT / 'data/research_outputs/vegetation_audit'
RULE = FilterRules(vegetation_ndvi_min=0.20, vegetation_ndbi_max=0.10)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(records, scenes, path, title):
    if not records:
        return
    fig, axes = plt.subplots(len(records), 4, figsize=(14, 3.3 * len(records)), squeeze=False)
    for row, r in enumerate(records):
        scene = scenes[r['city']]
        before, after, labels, candidate = [scene[k] for k in ['before', 'after', 'labels', 'candidate']]
        geometry = r['crop']
        mask = crop_array(labels == r['component_id'], geometry, is_mask=True)
        keep = crop_array(candidate & (labels == r['component_id']), geometry, is_mask=True)
        for j, image in enumerate([before, after, after, after]):
            axes[row, j].imshow(rgb_image(crop_array(image, geometry)))
        for j, chosen in [(2, mask), (3, keep)]:
            overlay = np.zeros((*mask.shape, 4)); overlay[chosen] = (1, 0, 0, .6)
            axes[row, j].imshow(overlay)
        axes[row, 0].set_title(r['id'] + ' / before', fontsize=10)
        axes[row, 1].set_title('After / user: ' + r['review'], fontsize=10)
        axes[row, 2].set_title('Existing candidate region', fontsize=10)
        axes[row, 3].set_title(f"Trial mask / {r['removed_fraction']:.0%} area removed", fontsize=10)
        for ax in axes[row]:
            ax.axis('off')
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(path, dpi=115); plt.close(fig)


def main():
    source = ROOT / 'data/research_outputs/oscd_step3_filtered'
    split = json.loads((DATA / 'development_split.json').read_text())
    reviewed_report = json.loads((ROOT / 'data/research_outputs/semantic_assessment/report.json').read_text())
    raw_annotations = ROOT / 'data/research_outputs/semantic_assessment' / ('annotations_' + reviewed_report['annotation_sha256'][:12] + '.json')
    annotations = json.loads(raw_annotations.read_text())
    clarification = json.loads((ROOT / 'data/research_outputs/semantic_assessment/review_clarification.json').read_text())
    assert clarification['annotation_sha256'] == digest(raw_annotations)
    nuisance_ids = set(clarification['region_ids'])
    annotations = {r['id']: r for r in annotations['annotations']}
    manifest = json.loads((ROOT / 'data/research_outputs/remoteclip_large_comparison/manifest.json').read_text())
    review_regions = {r['id']: r for r in manifest['regions']}
    refined = {r['id']: r for r in json.loads((ROOT / 'data/research_outputs/oscd_step4_refined/regions.json').read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'masks').mkdir(exist_ok=True)
    rows, review_rows, inputs, scenes = [], [], {}, {}
    for location in development_records(json.loads((DATA / 'locations.json').read_text()), split):
        city = location['city']
        before, after, truth, valid = load_pair(location)
        source_path = source / f'{city}_{SUFFIX}.png'
        inputs[city] = digest(source_path)
        original = np.asarray(Image.open(source_path)) == 255
        labels, _ = ndimage.label(original, structure=np.ones((3, 3)))
        _, vegetation, layers = persistent_masks(before, after, valid, RULE)
        _, old_vegetation, old_layers = persistent_masks(before, after, valid)
        assert not np.any(original & old_vegetation), 'Source contains previously excluded vegetation'
        candidate = apply_exclusion(original, valid, vegetation)
        assert not np.any(candidate & ~original)
        Image.fromarray(candidate.astype('uint8') * 255).save(OUT / 'masks' / f'{city}.png')
        for name, prediction in [('existing', original), ('trial', candidate)]:
            rows.append({'city': city, 'split': 'validation' if city in split['validation'] else 'train',
                         'method': name, **metrics(counts(prediction, truth, valid)),
                         **removal_counts(original, prediction, truth, valid)})
        for rid, ref in review_regions.items():
            if ref['city'] != city:
                continue
            component = labels == ref['component_id']
            assert int(component.sum()) == ref['area_pixels']
            group = 'vegetation_color_change' if rid in nuisance_ids else ('confirmed_change' if annotations[rid]['visible_change'] == 'yes' else 'uncertain')
            area = int(component.sum())
            removed = int(np.count_nonzero(component & ~candidate))
            item = {'id': rid, 'city': city, 'split': ref['split'], 'review': group,
                    'component_id': ref['component_id'], 'crop': ref['crop'],
                    'area_pixels': area, 'removed_pixels': removed, 'removed_fraction': removed / area,
                    'old_persistent_vegetation_fraction': float(old_vegetation[component].mean()),
                    'old_vegetation_before_fraction': float(old_layers['vegetation_1'][component].mean()),
                    'old_vegetation_after_fraction': float(old_layers['vegetation_2'][component].mean()),
                    'remaining_pixels': area - removed,
                    'region_before_human': annotations[rid]['region_before'],
                    'region_after_human': annotations[rid]['region_after']}
            for date in [1, 2]:
                for index in ['ndvi', 'ndbi', 'mndwi']:
                    values = layers[f'{index}_{date}'][component]
                    item[f'{index}_{date}_p10_p50_p90'] = np.quantile(values, [.1, .5, .9]).tolist()
                    if index in ['ndvi', 'ndbi']:
                        item[f'{index}_{date}_old_rule_failure_fraction'] = float((values <= .3 if index == 'ndvi' else values >= 0).mean())
            item['existing_region_interpretation'] = refined[rid]['transition_hypothesis']
            review_rows.append(item)
        if city in {r['city'] for r in review_regions.values()}:
            scenes[city] = {'before': before, 'after': after, 'labels': labels, 'candidate': candidate}
        print(city, 'trial removed', int((original & ~candidate).sum()), flush=True)
    # Source masks must still match their original hashes.
    assert all(digest(source / f'{city}_{SUFFIX}.png') == h for city, h in inputs.items())
    summary = {s: {mode: aggregate([r for r in rows if r['split'] == s and r['method'] == mode])
                   for mode in ['existing', 'trial']} for s in ['train', 'validation']}
    original_report = json.loads((source / 'report.json').read_text())
    for s in ['train', 'validation']:
        assert summary[s]['existing'] == original_report['results'][s]['irmad_indices_dinov3']['water_vegetation_filtered'], 'Existing metrics were not reproduced'
    groups = {}
    for group in ['vegetation_color_change', 'confirmed_change', 'uncertain']:
        selected = [r for r in review_rows if r['review'] == group]
        total = sum(r['area_pixels'] for r in selected)
        removed = sum(r['removed_pixels'] for r in selected)
        groups[group] = {'pairs': len(selected), 'pixels': total, 'removed_pixels': removed,
                         'removed_fraction': removed / total if total else None,
                         'components_fully_removed': sum(r['remaining_pixels'] == 0 for r in selected),
                         'components_at_least_90_percent_removed': sum(r['removed_fraction'] >= .9 for r in selected)}
    report = {'experiment': 'Fixed mild relaxation of persistent-vegetation filter',
              'candidate_rules': asdict(RULE), 'existing_rules': asdict(FilterRules()),
              'status': 'diagnostic trial only; existing pipeline unchanged',
              'annotation_sha256': digest(raw_annotations), 'source_masks_sha256': inputs,
              'code_sha256': digest(Path(__file__)), 'groups': groups, 'binary_metrics': summary,
              'regions': review_rows, 'official_test_evaluated': False,
              'limitations': ['Rule designed after inspecting reviewed validation-region indices; this is a development trial, not held-out evaluation.',
                             'Only both-date spectral vegetation evidence is changed. No model inference, training, or threshold grid search.',
                             'Removed area on a reviewed component is not a pixel-level semantic accuracy measure.',
                             'Color-change causes are not established. Uncertain cases are not counted as successes or failures.',
                             'No reviewed examples are labeled vegetation-to-built-up; preservation of that class is unverified.']}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    write_csv(OUT / 'binary_metrics.csv', rows)
    write_csv(OUT / 'region_diagnostics.csv', [{k: v for k, v in r.items() if k != 'crop'} for r in review_rows])
    draw([r for r in review_rows if r['review'] == 'vegetation_color_change'], scenes,
         OUT / 'vegetation_color_comparison.png', 'Vegetation-color cases: fixed mild trial, not adopted')
    draw([r for r in review_rows if r['review'] == 'confirmed_change' and r['city'] != 'beirut'], scenes,
         OUT / 'confirmed_change_comparison.png', 'Confirmed validation changes: check lost area as well as retained components')
    selected = [max([r for r in review_rows if r['city'] == 'beihai' and r['review'] == group],
                    key=lambda r: r['area_pixels']) for group in ['vegetation_color_change', 'confirmed_change']]
    draw(selected, scenes, OUT / 'beihai_example.png',
         'Beihai: largest vegetation-color case and largest confirmed change / trial masks')
    lines = ['# Vegetation-color diagnostic trial', '',
             'The original eight no answers denote vegetation-color changes outside the urban-change target. Original masks and annotations are unchanged.', '',
             'Existing rule: both dates NDVI > 0.30, NDBI < 0, MNDWI < 0. Trial: both dates NDVI > 0.20, NDBI < 0.10, MNDWI < 0, excluding water. Four-pixel cleanup is unchanged.', '',
             '## Reviewed components', '', '| User group | Pairs | Area removed | Entire components removed |', '|---|---:|---:|---:|']
    for group, g in groups.items():
        lines.append(f"| {group} | {g['pairs']} | {g['removed_fraction']:.1%} | {g['components_fully_removed']} |")
    lines += ['', '## Full validation scenes against OSCD binary labels', '', '| Mask | Mean location F1 | Pooled precision | Pooled recall |', '|---|---:|---:|---:|']
    for mode, stats in summary['validation'].items():
        lines.append(f"| {mode} | {stats['macro_f1']:.4f} | {stats['micro']['precision']:.4f} | {stats['micro']['recall']:.4f} |")
    val_existing, val_trial = summary['validation']['existing']['micro'], summary['validation']['trial']['micro']
    lines += ['', f"Validation removal: {val_existing['fp'] - val_trial['fp']} OSCD-negative prediction pixels and {val_existing['tp'] - val_trial['tp']} OSCD-positive prediction pixels.", '',
              'All original valid pixels are scored. Removed OSCD-positive pixels become false negatives. Existing-mask metrics reproduce the previous report exactly.', '',
              'The diagnostic table reports per-date index distributions and which existing thresholds fail. Several vegetation-color cases have weak NDVI / positive NDBI, overlapping a confirmed vegetation-to-bare-ground example. Relaxing index thresholds cannot be assumed to distinguish those causes.', '',
              'No independent final test was evaluated. The rule was designed after inspecting the reviewed development locations. No general improvement or preserved vegetation-to-built-up performance is established.', '',
              'The trial gives a small validation F1 improvement but does not eliminate any of the eight reviewed vegetation-color components. It is not adopted as a solution. A stronger automatic veto is unsupported by this experiment.', '',
              'Trial masks are saved separately under masks/. Existing pipeline masks are not replaced. Review vegetation_color_comparison.png and confirmed_change_comparison.png before considering any adoption.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'groups': groups, 'validation': summary['validation']}, indent=2))


if __name__ == '__main__':
    main()
