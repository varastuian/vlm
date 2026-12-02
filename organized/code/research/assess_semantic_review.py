"""Assess human-reviewed crop context labels; keep region labels as a separate task."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/research_outputs/remoteclip_large_comparison'
OUT = ROOT / 'data/research_outputs/semantic_assessment'
CLASSES = ['built_up', 'vegetation', 'water', 'bare_ground', 'agriculture',
           'paved_surface', 'mixed_land_cover']
DATES = ['before', 'after']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    args = parser.parse_args()
    raw = args.annotations.read_bytes()
    annotations = json.loads(raw)
    manifest_path = SOURCE / 'manifest.json'
    assert annotations['schema_version'] == 1
    assert annotations['manifest_sha256'] == hashlib.sha256(manifest_path.read_bytes()).hexdigest(), 'Wrong review set'
    manifest = json.loads(manifest_path.read_text())
    inventory = {r['id']: r for r in manifest['regions']}
    records = annotations['annotations']
    assert len(records) == len({r['id'] for r in records}) == len(inventory)
    assert {r['id'] for r in records} == set(inventory)
    for r in records:
        reference = inventory[r['id']]
        assert r['city'] == reference['city'] and r['split'] == reference['split']
        for target in ['context', 'region']:
            for date in DATES:
                assert r[f'{target}_{date}'] in ['', 'unknown', *CLASSES]
        assert r['visible_change'] in ['', 'yes', 'no', 'uncertain']
    predictions = json.loads((SOURCE / 'comparison.json').read_text())['models']
    rows = []
    scores = {}
    for arch, model in predictions.items():
        predicted = {p['id']: p for p in model['predictions']}
        confusion = Counter()
        correct = 0
        n = 0
        for r in records:
            for date in DATES:
                truth = r[f'context_{date}']
                if truth not in CLASSES:
                    continue
                guess = predicted[r['id']][date]['label']
                n += 1; correct += truth == guess
                confusion[(truth, guess)] += 1
                rows.append({'id': r['id'], 'city': r['city'], 'split': r['split'],
                             'date': date, 'model': arch, 'human_context': truth,
                             'predicted_context': guess, 'correct': truth == guess})
        scores[arch] = {'correct': correct, 'evaluated_context_date_crops': n,
                        'accuracy': correct / n if n else None,
                        'confusion': [{'human': a, 'predicted': b, 'count': count}
                                      for (a, b), count in sorted(confusion.items())]}
    complete = [r for r in records if all(r[f'{target}_{d}'] for target in ['context', 'region'] for d in DATES) and r['visible_change']]
    reviewed = [r for r in records if r['visible_change'] or any(r[f'{target}_{d}'] for target in ['context', 'region'] for d in DATES)]
    coverage = {target: {
        'pairs_with_both_date_labels': sum(all(r[f'{target}_{d}'] for d in DATES) for r in records),
        'scorable_date_labels': sum(r[f'{target}_{d}'] in CLASSES for r in records for d in DATES),
        'unknown_date_labels': sum(r[f'{target}_{d}'] == 'unknown' for r in records for d in DATES),
        'blank_date_labels': sum(r[f'{target}_{d}'] == '' for r in records for d in DATES),
    } for target in ['context', 'region']}
    context_support = Counter(r[f'context_{d}'] for r in records for d in DATES if r[f'context_{d}'] in CLASSES)
    region_transitions = Counter((r['region_before'], r['region_after']) for r in records
                                 if r['region_before'] in CLASSES and r['region_after'] in CLASSES)
    digest = hashlib.sha256(raw).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    clarification = None
    clarification_path = OUT / 'review_clarification.json'
    if clarification_path.exists():
        candidate = json.loads(clarification_path.read_text())
        if candidate['annotation_sha256'] == digest:
            assert set(candidate['region_ids']) == {r['id'] for r in records if r['visible_change'] == 'no'}
            clarification = candidate
    (OUT / f'annotations_{digest[:12]}.json').write_bytes(raw)
    report = {'annotation_sha256': digest, 'manifest_sha256': annotations['manifest_sha256'],
              'reviewed_pairs': len(reviewed), 'complete_pairs': len(complete), 'available_pairs': len(records),
              'reviewed_locations': dict(Counter(r['city'] for r in reviewed)),
              'reviewed_splits': dict(Counter(r['split'] for r in reviewed)),
              'context_class_support': dict(context_support), 'context_metrics': scores,
              'label_coverage': coverage,
              'region_transition_annotations': [{'before': a, 'after': b, 'count': n} for (a, b), n in sorted(region_transitions.items())],
              'visible_change_annotations': dict(Counter(r['visible_change'] for r in reviewed)),
              'user_clarification': clarification,
              'region_semantic_accuracy': None, 'official_test_evaluated': False,
              'limitation': 'Single-reviewer pilot on selected regions; not an independent benchmark. Crop context predictions are not region transition predictions.'}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2))
    if rows:
        with (OUT / 'context_predictions.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ['# Semantic review assessment', '',
             f'{len(reviewed)}/{len(records)} pairs have a human review; {len(complete)} have every field filled. Reviewed locations: {report["reviewed_locations"]}.', '',
             f'Original form answers: {report["visible_change_annotations"]}. Answers count as reviews even when land-cover fields are blank.', '',
             *([f'User clarification: {clarification["interpretation"]} Vegetation color changes are present in these eight cases; their seasonal or illumination causes have not been established. Original JSON answers are preserved.', ''] if clarification else []),
             f'Whole-crop context: {coverage["context"]["scorable_date_labels"]}/48 scorable date labels; highlighted region: {coverage["region"]["scorable_date_labels"]}/48. Blank fields are not inferred from a no-change answer.', '',
             '## Whole-crop context classification', '',
             '| Model | Correct / reviewed date crops | Agreement with human labels |',
             '|---|---:|---:|']
    for arch, score in scores.items():
        accuracy = f'{score["accuracy"]:.1%}' if score['accuracy'] is not None else 'not available'
        lines.append(f'| {arch} | {score["correct"]}/{score["evaluated_context_date_crops"]} | {accuracy} |')
    lines += ['', f'Human class support: {dict(context_support)}.', '',
              'Blank and unknown labels are not scored. All seven predefined model classes remain eligible; mixed_land_cover is scored as a real class.', '',
              '## Confusions', '', '| Model | Human context | Predicted context | Count |', '|---|---|---|---:|']
    for arch, score in scores.items():
        for c in score['confusion']:
            lines.append(f'| {arch} | {c["human"]} | {c["predicted"]} | {c["count"]} |')
    lines += ['', '## Highlighted-region annotations', '', '| Before | After | Pairs |', '|---|---|---:|']
    for (a, b), n in sorted(region_transitions.items()):
        lines.append(f'| {a} | {b} | {n} |')
    lines += ['', 'These transitions come from the human review; they are not model predictions. Region transition accuracy is not computed against whole-crop CLIP labels.', '',
              f'Original yes/no/uncertain review: {report["visible_change_annotations"]}. Same-class before/after labels do not imply no real change.', '',
              '## Interpretation and next action', '',
              'Most supplied context labels are mixed land cover, while the target regions have specific transitions. This illustrates a context-versus-region mismatch. Low crop-context agreement does not itself measure urban-change detection accuracy.', '',
              ('The eight no answers refer to vegetation color changes outside the intended urban-change target, not an absence of all observable change. Inspect why the existing vegetation filter retained them, and evaluate any adjustment against vegetation-to-built-up conversions as well as retained color changes. Do not remove all vegetation-related transitions.' if clarification else 'Use the yes/no/uncertain reviews to distinguish candidate-mask false detections from semantic interpretation errors.') + ' Do not treat uncertain cases as either confirmed changes or confirmed nonchanges. These selected largest components do not establish full-scene precision or recall.', '',
              'Keep reviewed training examples for debugging and validation examples for development checks. Investigate confirmed-change regions separately from crop context. For uncertain cases, inspect wider scene context or retain uncertainty; extra context cannot create missing spatial detail. Treat paved_surface versus bare_ground cautiously at Sentinel-2 resolution. Additional independent evidence may resolve some ambiguous cases.', '',
              'Do not fine-tune a backbone on this tiny, geographically concentrated set. Candidate improvements can use frozen features, region evidence, and uncertainty handling, but must be assessed separately on new locations. The existing validation locations are development data, not an untouched final test.', '',
              'The source JSON is preserved byte-for-byte beside this report. Original annotations and pipeline outputs were not overwritten.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
