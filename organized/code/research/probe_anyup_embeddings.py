"""Fair, exploratory city-held-out comparison of frozen AnyUp region embeddings."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

from oscd_baseline import ROOT
from oscd_dinov3 import write_csv
from probe_frozen_change_features import FEATURES, auc, classification, fit_probe

OUT = ROOT / 'data/research_outputs/anyup_embedding_probe'
INDEX_FEATURES = ['ndvi_1', 'ndvi_2', 'ndbi_1', 'ndbi_2', 'mndwi_1', 'mndwi_2']
PCA_DIM = 4  # Fixed before this experiment; no component/hyperparameter search.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pca_fit(train, dimensions=PCA_DIM):
    """PCA fitted only to training-city representations, without whitening."""
    if train.ndim != 2 or not np.isfinite(train).all() or not 1 <= dimensions < min(train.shape):
        raise ValueError('Insufficient finite training examples for fixed PCA dimension')
    mean = train.mean(0)
    _, singular, vectors = np.linalg.svd(train - mean, full_matrices=False)
    basis = vectors[:dimensions]
    variance_fraction = float(np.sum(singular[:dimensions] ** 2) / np.sum(singular ** 2))
    return mean, basis, variance_fraction


def evaluate(x_train, y_train, x_test):
    mean, std, weights = fit_probe(x_train, y_train)
    score = expit(((x_test - mean) / std) @ weights[:-1] + weights[-1])
    return score, {'logistic_mean': mean, 'logistic_std': std, 'logistic_weights': weights}


def main():
    feature_path = ROOT / 'data/research_outputs/oscd_anyup/region_embeddings.npz'
    old_probe_path = ROOT / 'data/research_outputs/frozen_feature_probe/report.json'
    anyup_report_path = ROOT / 'data/research_outputs/oscd_anyup/report.json'
    prior = json.loads(old_probe_path.read_text())
    records = {r['id']: r for r in prior['regions']}
    known = sorted([r for r in records.values() if r['review'] != 'uncertain'], key=lambda r: r['id'])
    assert len(known) == 17
    ids = [r['id'] for r in known]
    y = np.array([r['review'] == 'confirmed_change' for r in known], dtype=int)
    cities = np.array([r['city'] for r in known])
    with np.load(feature_path) as z:
        index = {rid: i for i, rid in enumerate(z['ids'].tolist())}
        embedding_features = {}
        for method in ['bilinear_features', 'anyup_features']:
            before = np.stack([z[method + '_before'][index[rid]] for rid in ids]).astype('float64')
            after = np.stack([z[method + '_after'][index[rid]] for rid in ids]).astype('float64')
            assert before.shape == after.shape == (17, 768)
            np.testing.assert_allclose(np.linalg.norm(before, axis=1), 1, atol=1e-5)
            np.testing.assert_allclose(np.linalg.norm(after, axis=1), 1, atol=1e-5)
            # Preserve temporal order as well as the magnitude of semantic change.
            embedding_features[method] = np.concatenate([before, after, np.abs(after - before)], axis=1)
    spectral = np.array([[r[k] for k in INDEX_FEATURES] for r in known])
    baseline = np.array([[r[k] for k in FEATURES] for r in known])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'fold_models').mkdir(exist_ok=True)
    methods = ['summary_scores_indices', 'bilinear_embeddings_indices', 'anyup_embeddings_indices']
    scores = {method: np.full(17, np.nan) for method in methods}
    folds = []
    for city in sorted(set(cities)):
        train, test = cities != city, cities == city
        assert set(y[train]) == {0, 1}
        fold = {'held_out_city': city, 'train_ids': [ids[i] for i in np.flatnonzero(train)],
                'test_ids': [ids[i] for i in np.flatnonzero(test)], 'models': {}}
        for method in methods:
            artifact = {}
            if method == 'summary_scores_indices':
                x_train, x_test = baseline[train], baseline[test]
            else:
                key = 'anyup_features' if method.startswith('anyup') else 'bilinear_features'
                features = embedding_features[key]
                mean, basis, retained = pca_fit(features[train])
                x_train = np.concatenate([(features[train] - mean) @ basis.T, spectral[train]], axis=1)
                x_test = np.concatenate([(features[test] - mean) @ basis.T, spectral[test]], axis=1)
                artifact.update(pca_mean=mean, pca_basis=basis)
                fold['models'][method] = {'train_pca_variance_fraction': retained, 'head_input_dimensions': x_train.shape[1]}
            prediction, logistic = evaluate(x_train, y[train], x_test)
            artifact.update(logistic)
            scores[method][test] = prediction
            np.savez_compressed(OUT / 'fold_models' / f'{city}_{method}.npz', **artifact)
            fold['models'].setdefault(method, {})['metrics'] = classification(y[test], (prediction >= .5).astype(int))
        folds.append(fold)
    summaries = {}
    for method in methods:
        assert np.isfinite(scores[method]).all()
        summaries[method] = {**classification(y, (scores[method] >= .5).astype(int)),
                             'descriptive_pooled_oof_auc': auc(y, scores[method])}
    # The reused summary baseline must reproduce the previous city-held-out trial.
    assert classification(y, (scores[methods[0]] >= .5).astype(int)) == prior['probe_metrics']
    for i, r in enumerate(known):
        assert abs(scores[methods[0]][i] - r['held_city_out_probe_score']) < 1e-7
    rows = []
    for i, r in enumerate(known):
        row = {'id': r['id'], 'city': r['city'], 'original_split': r['original_split'], 'human_label': r['review']}
        for method in methods:
            row[method + '_score'] = float(scores[method][i])
            row[method + '_prediction'] = 'target_change' if scores[method][i] >= .5 else 'vegetation_color_change'
        rows.append(row)
    write_csv(OUT / 'held_city_out_predictions.csv', rows)
    report = {'protocol': 'Exploratory leave-one-reviewed-city-out; fixed balanced L2 logistic head; no search',
              'representation': 'Concatenate normalized mask-pooled before, after, abs(after-before): 2304 dimensions; train-only PCA to 4; add 6 spectral index medians',
              'logistic': {'l2': 1, 'class_balanced': True, 'threshold': .5, 'standardization': 'train fold only'},
              'methods': summaries, 'folds': folds, 'predictions': rows,
              'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [feature_path, old_probe_path, anyup_report_path]},
              'code_sha256': sha(Path(__file__)), 'backbone_training': False, 'production_masks_changed': False,
              'official_test_evaluated': False,
              'limitations': ['Only 17 reviewed regions: 9 target changes, 8 vegetation-color cases, 3 cities; 7 uncertain cases excluded.',
                             'Same fixed head and PCA dimension used for both upsamplers; no hyperparameter or decision-threshold search.',
                             'The exploratory folds reuse original validation labels for training when another city is held out; not the frozen OSCD benchmark.',
                             'PCA, logistic scaling and fitting use training cities only; no held-city feature fitting.',
                             'These are component decisions, not pixel F1, multiclass transitions, QA accuracy or a SOTA comparison.',
                             'Pooled OOF scores are uncalibrated and come from separate city-fold heads; pooled AUC is descriptive.',
                             'Repeating experiments on this tiny reviewed set does not create an independent test.']}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    figure, axes = plt.subplots(1, 3, figsize=(17, 7), sharey=True)
    for ax, method in zip(axes, methods):
        for i, r in enumerate(known):
            ax.scatter(scores[method][i], i, color='#1565c0' if y[i] else '#bf360c', s=45)
        ax.axvline(.5, color='black', ls='--', lw=1)
        ax.set(title=method.replace('_', '\n'), xlabel='Held-city-out score (uncalibrated)', xlim=(-.02, 1.02))
        ax.set_yticks(range(len(ids)), ids)
    figure.suptitle('Blue: confirmed target change / orange: vegetation-color change / same held-city-out folds')
    figure.tight_layout(rect=(0, 0, 1, .94)); figure.savefig(OUT / 'head_comparison.png', dpi=150); plt.close(figure)
    lines = ['# AnyUp embedding classifier pilot', '',
             'Same 17 reviewed regions, same held-city-out folds, same head settings. Networks are frozen. Seven uncertain cases are excluded.', '',
             '| Inputs | Confirmed changes kept / 9 | Vegetation-color cases rejected / 8 | Agreement / 17 |', '|---|---:|---:|---:|']
    for method, stats in summaries.items():
        lines.append(f"| {method} | {stats['tp']} | {stats['tn']} | {stats['accuracy']:.1%} |")
    lines += ['', 'The embedding heads concatenate before, after, and absolute difference vectors (2304 dimensions), use PCA with exactly four components fitted within training cities, and add the six spectral medians. The baseline uses the prior eight summary-score/index features. All heads use train-only standardization and balanced logistic regression with L2=1 and score cutoff=0.5.', '',
              'The original summary baseline reproduced its earlier scores within 1e-7. Both embedding methods use identical folds and settings; no parameter search was done.', '',
              'These small, repeatedly inspected pilot results cannot establish general improvement. A city-held-out fold prevents within-city fitting leakage, but does not make this a fresh independent benchmark. Original validation labels are used in some exploratory training folds.', '',
              'No production head was fitted or applied, and no detector masks were changed. Saved fold_models/ are diagnostic artifacts, not deployment models. See held_city_out_predictions.csv for individual errors and report.json for all fold provenance.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
