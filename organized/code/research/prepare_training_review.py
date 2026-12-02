"""Freeze a geographically broader, unlabeled training-only candidate review batch."""
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from oscd_baseline import ROOT, DATA, load_pair
from oscd_remoteclip import SUFFIX, crop_array, crop_geometry, extract_regions, rgb_image

OUT = ROOT / 'data/research_outputs/training_annotation_batch1'
CITIES = ['bordeaux', 'cupertino', 'hongkong', 'mumbai', 'pisa', 'saclay_e']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_regions(records, city):
    eligible = [r for r in records if r['city'] == city and r['area_pixels'] >= 32
                and max(r['bbox_xyxy'][2] - r['bbox_xyxy'][0], r['bbox_xyxy'][3] - r['bbox_xyxy'][1]) + 32 <= 256]
    selected = []
    for veg in [True, False]:
        candidates = [r for r in eligible if (max(r['evidence_before']['mean_ndvi'], r['evidence_after']['mean_ndvi']) > .25) == veg]
        chosen = []
        for r in sorted(candidates, key=lambda x: (-x['area_pixels'], x['component_id'])):
            if all(np.linalg.norm(np.array(r['centroid_xy_pixels']) - np.array(x['centroid_xy_pixels'])) >= 32 for x in selected + chosen):
                chosen.append(r)
            if len(chosen) == 4:
                break
        if len(chosen) != 4:
            raise ValueError(f'Insufficient spatially separated candidates: {city}, vegetation stratum={veg}')
        selected.extend(chosen)
    return sorted(selected, key=lambda r: r['component_id'])


def main():
    split = json.loads((DATA / 'development_split.json').read_text())
    assert set(CITIES).issubset(split['train'])
    assert not set(CITIES) & (set(split['validation']) | set(split['test']))
    source = ROOT / 'data/research_outputs/oscd_step4_refined/regions.json'
    source_records = json.loads(source.read_text())
    inventory = {r['city']: r for r in json.loads((DATA / 'locations.json').read_text())}
    prior_ids = {r['id'] for r in json.loads((ROOT / 'data/research_outputs/remoteclip_large_comparison/manifest.json').read_text())['regions']}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    manifest = {'batch_id': 'training_batch1', 'schema_version': 2, 'split': 'train', 'cities': CITIES,
                'selection': {'regions_per_city': 8, 'per_spectral_stratum': 4,
                              'vegetation_proxy': 'max(before_mean_NDVI, after_mean_NDVI) > 0.25; not a label',
                              'min_area_pixels': 32, 'max_bbox_side_plus_padding': 256,
                              'min_centroid_distance_pixels': 32, 'within_stratum': 'largest first, component ID tie break',
                              'local_crop_min_side': 96, 'local_padding': 16,
                              'wide_crop_side': 'max(192, 2 * local crop side)',
                              'truth_used_for_sampling': False, 'verified_class_balance': None},
                'source_region_metadata_sha256': sha(source), 'source_masks_sha256': {},
                'source_images_sha256': {}, 'input_sha256': {}, 'regions': [],
                'official_test_evaluated': False, 'existing_annotations_changed': False}
    display_regions = []
    for city in CITIES:
        location = inventory[city]
        assert location['official_split'] == 'train'
        chosen = select_regions(source_records, city)
        before, after, _, valid = load_pair(location)  # Train GT is not used for selection or display.
        path = ROOT / 'data/research_outputs/oscd_step3_filtered' / f'{city}_{SUFFIX}.png'
        manifest['source_masks_sha256'][city] = sha(path)
        # Provenance of the exact bands from which the fixed RGB render is made.
        image_directory = ROOT / location['image_directory']
        for date in [1, 2]:
            for band_path in sorted((image_directory / f'imgs_{date}_rect').glob('*.tif')):
                manifest['source_images_sha256'][str(band_path.relative_to(ROOT))] = sha(band_path)
        mask = np.asarray(Image.open(path)) == 255
        labels, _ = extract_regions(mask)
        for r in chosen:
            assert r['id'] not in prior_ids and r['split'] == 'train'
            component = labels == r['component_id']
            assert component.sum() == r['area_pixels']
            assert np.all(valid[component])
            h, w = component.shape
            local = crop_geometry(r['bbox_xyxy'], h, w, padding=16, min_side=96)
            wide = crop_geometry(r['bbox_xyxy'], h, w, padding=0, min_side=max(192, local['square_side_pixels'] * 2))
            entry = {k: r[k] for k in ['id', 'city', 'component_id', 'area_pixels', 'bbox_xyxy', 'centroid_xy_pixels']}
            entry['original_split'] = 'train'
            entry['spectral_selection_stratum'] = 'vegetation_proxy' if max(r['evidence_before']['mean_ndvi'], r['evidence_after']['mean_ndvi']) > .25 else 'other_proxy'
            entry['crop'] = {'local': local, 'wide': wide}
            entry['files'] = {}
            display = {'id': r['id'], 'city': city}
            stem = r['id'].replace(':', '_')
            for name, geometry in [('local', local), ('wide', wide)]:
                entry['files'][name] = {}; display[name] = {}
                for kind, array in [('before', before), ('after', after), ('mask', component)]:
                    file = OUT / 'images' / f'{stem}_{name}_{kind}.png'
                    image = (Image.fromarray(crop_array(array, geometry, is_mask=True).astype('uint8') * 255)
                             if kind == 'mask' else rgb_image(crop_array(array, geometry)))
                    image.save(file)
                    relative = str(file.relative_to(OUT))
                    entry['files'][name][kind] = relative
                    manifest['input_sha256'][relative] = sha(file)
                    display[name][kind] = 'data:image/png;base64,' + base64.b64encode(file.read_bytes()).decode()
                assert np.count_nonzero(np.asarray(Image.open(OUT / entry['files'][name]['mask']))) == r['area_pixels']
            manifest['regions'].append(entry); display_regions.append(display)
        print(city, '8 candidates prepared', flush=True)
    assert len(manifest['regions']) == len({r['id'] for r in manifest['regions']}) == 48
    assert Counter(r['city'] for r in manifest['regions']) == {city: 8 for city in CITIES}
    manifest_path = OUT / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old != manifest:
            raise ValueError('Frozen batch differs; create a new batch rather than replacing review identities')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    data = {'batch_id': manifest['batch_id'], 'manifest_sha256': sha(manifest_path), 'regions': display_regions}
    template = Path(__file__).with_name('training_review_template.html').read_text(encoding='utf-8')
    (OUT / 'review.html').write_text(template.replace('__DATA__', json.dumps(data).replace('</', '<\\/')), encoding='utf-8')
    blank = {'schema_version': 2, 'batch_id': data['batch_id'], 'manifest_sha256': data['manifest_sha256'],
             'annotation_source': 'unlabeled template; no human labels assigned', 'annotations': [
                 {'id': r['id'], 'city': r['city'], 'original_split': 'train', 'change_type': '', 'confidence': '',
                  'region_before': '', 'region_after': '', 'notes': ''} for r in manifest['regions']]}
    blank_path = OUT / 'blank_labels.json'
    if not blank_path.exists():
        blank_path.write_text(json.dumps(blank, indent=2), encoding='utf-8')
    (OUT / 'README.md').write_text('''# Training review, batch 1

Open review.html in a browser. Everything is embedded for offline review.
Start with the eight Bordeaux examples, then download JSON and return it for a
taxonomy check. The other five cities can follow once the definitions are clear.

Required: change type and confidence. Before/after region cover and notes are
optional. Model predictions and spectral selection strata are hidden. Wider
context, both-date overlays and opacity controls help inspect the same region.

New schema 2 separates vegetation appearance, built-environment change, other
surface change, no observable change and uncertainty. Vegetation-to-bare-ground
alone does not prove urban development. Do not automatically collapse other
surface change into a positive or negative training class. Independent review
is desirable for ambiguous examples.

All 48 regions come from six existing training cities, eight per city. Four per
city were selected with a vegetation-related index proxy and four from other
patterns. Actual class balance is unknown until reviewed. Sampling uses area,
spatial separation and unlabeled spectral metadata; neither binary ground truth
nor RemoteCLIP predictions determine selection. This is detector-candidate
sampling and cannot measure missed-change recall or population class frequencies.

Source regions use the existing filtered detection masks; trial filters and the
AnyUp classifier are not applied. Component IDs are checked against source masks.
The original train/validation/test allocation is unchanged. No official test
scene is opened. Existing pilot labels remain separate and unchanged.

Download labels before closing. Browser autosave is a convenience; restore your
downloaded schema-2 JSON to continue this batch. The earlier pilot's schema-1
file belongs in its earlier form and is not accepted here.
''', encoding='utf-8')
    print(OUT / 'review.html')


if __name__ == '__main__':
    main()
