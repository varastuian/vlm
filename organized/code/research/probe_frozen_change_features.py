"""Explore existing DINO evidence and a tiny location-held-out linear probe.

No backbone training, threshold search, mask replacement, or OSCD test-scene use.
Manual labels define target change versus vegetation-color appearance change.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from oscd_baseline import ROOT, DATA, aggregate, counts, load_pair, metrics
from oscd_dinov3 import development_records, write_csv
from oscd_nuisance_filter import apply_exclusion
from oscd_remoteclip import SUFFIX

OUT = ROOT / 'data/research_outputs/frozen_feature_probe'
THRESHOLD = .20  # Next value above .15 in the earlier detector's existing grid.
FEATURES = ['dino_median', 'dino_p90', 'ndvi_1', 'ndvi_2', 'ndbi_1', 'ndbi_2', 'mndwi_1', 'mndwi_2']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_probe(x, y):
    """Train-only standardization and balanced logistic regression, fixed L2=1."""
    if set(y) != {0, 1}:
        raise ValueError('Both classes required in each training fold')
    mean, std = x.mean(0), x.std(0)
    std = np.maximum(std, 1e-6)
    z = (x - mean) / std
    weight = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))

    def objective(theta):
        logits = z @ theta[:-1] + theta[-1]
        loss = np.mean(weight * (np.logaddexp(0, logits) - y * logits)) + .5 * np.sum(theta[:-1] ** 2)
        residual = weight * (expit(logits) - y) / len(y)
        grad = np.r_[z.T @ residual + theta[:-1], residual.sum()]
        return loss, grad

    result = minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method='L-BFGS-B',
                      options={'maxiter': 500, 'gtol': 1e-8})
    if not result.success:
        raise RuntimeError(result.message)
    return mean, std, result.x


def classification(y, predicted):
    tp = int(np.sum((y == 1) & (predicted == 1)))
    tn = int(np.sum((y == 0) & (predicted == 0)))
    fp = int(np.sum((y == 0) & (predicted == 1)))
    fn = int(np.sum((y == 1) & (predicted == 0)))
    return {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, 'accuracy': (tp + tn) / len(y),
            'target_change_recall': tp / (tp + fn) if tp + fn else None,
            'vegetation_color_rejection': tn / (tn + fp) if tn + fp else None}


def auc(y, score):
    positive = y == 1
    if not positive.any() or positive.all():
        return None
    n1, n0 = positive.sum(), (~positive).sum()
    return float((rankdata(score)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    audit_path = ROOT / 'data/research_outputs/vegetation_audit/report.json'
    audit = json.loads(audit_path.read_text())
    reviewed = {r['id']: r for r in audit['regions']}
    split = json.loads((DATA / 'development_split.json').read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'trial_masks').mkdir(exist_ok=True)
    records, binary_rows, hashes = [], [], {}
    for location in development_records(json.loads((DATA / 'locations.json').read_text()), split):
        city = location['city']
        score_path = ROOT / 'data/research_outputs/oscd_step3/evidence' / f'{city}.npz'
        source_path = ROOT / 'data/research_outputs/oscd_step3_filtered' / f'{city}_{SUFFIX}.png'
        index_path = ROOT / 'data/research_outputs/oscd_step3_filtered/exclusions' / f'{city}.npz'
        for path in [score_path, source_path, index_path]:
            hashes[str(path.relative_to(ROOT))] = sha(path)
        with np.load(score_path) as cache:
            score = cache['score'].copy()
        with np.load(index_path) as cache:
            index = {k: cache[k].copy() for k in cache.files}
        original = np.asarray(Image.open(source_path)) == 255
        labels, _ = ndimage.label(original, structure=np.ones((3, 3)))
        _, _, truth, valid = load_pair(location)
        assert np.array_equal(valid, index['valid'])
        trial = apply_exclusion(original, valid, score <= THRESHOLD)
        assert not np.any(trial & ~original)
        Image.fromarray(trial.astype('uint8') * 255).save(OUT / 'trial_masks' / f'{city}.png')
        for name, prediction in [('existing', original), ('stricter_dino', trial)]:
            binary_rows.append({'city': city, 'split': 'validation' if city in split['validation'] else 'train',
                                'method': name, **metrics(counts(prediction, truth, valid))})
        for rid, ref in reviewed.items():
            if ref['city'] != city:
                continue
            mask = labels == ref['component_id']
            assert int(mask.sum()) == ref['area_pixels']
            values = score[mask]
            row = {'id': rid, 'city': city, 'original_split': ref['split'], 'review': ref['review'],
                   'area_pixels': int(mask.sum()), 'remaining_after_stricter_dino': int(np.count_nonzero(mask & trial)),
                   'dino_median': float(np.median(values)), 'dino_p90': float(np.quantile(values, .9))}
            row.update({f'{name}_{date}': float(np.median(index[f'{name}_{date}'][mask]))
                        for name in ['ndvi', 'ndbi', 'mndwi'] for date in [1, 2]})
            records.append(row)
    known = [r for r in records if r['review'] != 'uncertain']
    x = np.array([[r[k] for k in FEATURES] for r in known])
    y = np.array([r['review'] == 'confirmed_change' for r in known], dtype=int)
    cities = np.array([r['city'] for r in known])
    assert len(known) == 17 and np.isfinite(x).all()
    oof = np.full(len(known), np.nan)
    folds = []
    # Each candidate is tested only when its entire city is absent from training.
    # This is a separate exploratory cross-validation protocol, not the frozen
    # OSCD train/validation benchmark: reviewed validation labels enter other folds.
    for city in sorted(set(cities)):
        train, test = cities != city, cities == city
        mean, std, theta = fit_probe(x[train], y[train])
        oof[test] = expit(((x[test] - mean) / std) @ theta[:-1] + theta[-1])
        folds.append({'held_out_city': city, 'train_ids': [known[i]['id'] for i in np.flatnonzero(train)],
                      'test_ids': [known[i]['id'] for i in np.flatnonzero(test)],
                      'train_mean': mean.tolist(), 'train_std': std.tolist(), 'weights': theta.tolist(),
                      'metrics': classification(y[test], (oof[test] >= .5).astype(int))})
    assert np.isfinite(oof).all()
    for r, value in zip(known, oof):
        r['held_city_out_probe_score'] = float(value)
        r['held_city_out_prediction'] = 'target_change' if value >= .5 else 'vegetation_color_change'
    classification_results = classification(y, (oof >= .5).astype(int))
    baseline = classification(y, np.ones_like(y))  # All 17 already triggered detector.
    summary = {s: {method: aggregate([r for r in binary_rows if r['split'] == s and r['method'] == method])
                   for method in ['existing', 'stricter_dino']} for s in ['train', 'validation']}
    dino_summary = {group: {'pairs': len([r for r in records if r['review'] == group]),
                           'original_area': sum(r['area_pixels'] for r in records if r['review'] == group),
                           'retained_area': sum(r['remaining_after_stricter_dino'] for r in records if r['review'] == group),
                           'components_fully_removed': sum(r['remaining_after_stricter_dino'] == 0 for r in records if r['review'] == group)}
                    for group in ['confirmed_change', 'vegetation_color_change', 'uncertain']}
    assert all(sha(ROOT / path) == expected for path, expected in hashes.items())
    report = {'protocol': 'Exploratory leave-one-reviewed-city-out balanced logistic probe; L2=1; threshold=0.5; no search',
              'features': FEATURES, 'folds': folds, 'probe_metrics': classification_results,
              'existing_candidate_baseline': baseline, 'dino_gate_threshold': THRESHOLD,
              'dino_gate_reviewed_groups': dino_summary, 'binary_metrics': summary,
              'dino_median_descriptive_auc_all_17': auc(y, x[:, 0]),
              'dino_median_descriptive_auc_original_validation_11': auc(y[cities != 'beirut'], x[cities != 'beirut', 0]),
              'regions': records, 'source_sha256': hashes, 'audit_sha256': sha(audit_path),
              'code_sha256': sha(Path(__file__)), 'production_masks_changed': False,
              'official_test_evaluated': False,
              'limitations': ['Only 17 labeled regions in 3 reviewed cities; single reviewer and biased largest-component selection.',
                             'Region features use detector-selected pixels, already conditioned on DINO >0.15.',
                             'Reviewed validation labels enter training in some probe folds; this does not replace the frozen geographic benchmark.',
                             'Each fold standardizes using training cities only; uncertain regions are excluded from fitting and scoring.',
                             'Probe scores are not calibrated probabilities. No model deployment, backbone tuning, or full-scene probe evaluation.',
                             'The proxy target is user-reviewed target change vs vegetation-color change, not a complete urban-change taxonomy.']}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    write_csv(OUT / 'held_city_out_predictions.csv', known)
    write_csv(OUT / 'binary_metrics.csv', binary_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    color = {'confirmed_change': '#1565c0', 'vegetation_color_change': '#bf360c', 'uncertain': '#777777'}
    for r in records:
        axes[0].scatter(r['dino_median'], r['ndvi_2'], color=color[r['review']], s=45)
    for group, c in color.items():
        axes[0].scatter([], [], color=c, label=group.replace('_', ' '))
    axes[0].set(xlabel='Median existing DINO distance inside region', ylabel='Median NDVI after', title='Existing features overlap')
    axes[0].legend(fontsize=8)
    for i, r in enumerate(known):
        axes[1].scatter(oof[i], i, color=color[r['review']], s=45)
    axes[1].axvline(.5, color='black', ls='--', lw=1)
    axes[1].set(yticks=range(len(known)), yticklabels=[r['id'] for r in known],
                xlabel='Held-city-out probe score (uncalibrated)', title='Tiny diagnostic probe: inspect errors')
    fig.tight_layout(); fig.savefig(OUT / 'feature_probe.png', dpi=160); plt.close(fig)
    lines = ['# Frozen-feature diagnostic', '',
             'Existing DINO evidence is already part of the detector. A larger distance means a larger feature difference; it is not proof of urban change.', '',
             '## Stricter DINO gate', '',
             'Fixed trial: apply DINO distance >0.20 to the existing mask, then the existing four-pixel cleanup. Original threshold was >0.15.', '',
             '| Reviewed group | Candidate area retained | Entire regions removed |', '|---|---:|---:|']
    for group, stats in dino_summary.items():
        lines.append(f"| {group} | {stats['retained_area']/stats['original_area']:.1%} | {stats['components_fully_removed']} |")
    lines += ['', '| Validation mask | Mean location F1 | Pooled recall |', '|---|---:|---:|']
    for method, stats in summary['validation'].items():
        lines.append(f"| {method} | {stats['macro_f1']:.4f} | {stats['micro']['recall']:.4f} |")
    lines += ['', '## Small classifier on frozen evidence', '',
              'Eight inputs: median/p90 DINO distance and median NDVI, NDBI, MNDWI at each date. All models remain frozen. Fixed class-balanced logistic fit, L2=1, score cutoff=0.5. Training-only standardization; each city is absent from its test fold.', '',
              f'Pooled held-city-out results on 9 target changes and 8 vegetation-color cases: {classification_results}.', '',
              f'Keeping every existing candidate gives: {baseline}.', '',
              'This is an exploratory 17-example cross-validation exercise, not a new independent benchmark or full-scene pixel F1 result. The 7 uncertain cases were excluded. Probe scores are not calibrated probabilities.', '',
              'The reviewed data are too small and geographically concentrated to support deploying this classifier. Differences between crop context and region evidence, and variation within each land-cover class, remain unresolved.', '',
              'Inspect held_city_out_predictions.csv and feature_probe.png. No original masks or annotations were changed; trial gate masks are separate under trial_masks/.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'probe': classification_results, 'gate': dino_summary, 'validation': summary['validation']}, indent=2))


if __name__ == '__main__':
    main()
