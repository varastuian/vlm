# Persistent water and vegetation exclusion experiment

Run after the completed Step 3 comparison:

```powershell
..\.venv-grest\Scripts\python.exe -m unittest discover -s scripts -p test_oscd_nuisance_filter.py -v
..\.venv-grest\Scripts\python.exe code/research/oscd_nuisance_filter.py
```

The script reads the cached Step 3 prediction masks and original development
imagery. It performs no network access, pretrained inference, training, DINO
threshold retuning, or official test evaluation. The original outputs remain
in `data/research_outputs/oscd_step3/`; new results are in `data/research_outputs/oscd_step3_filtered/`.

For each date independently, fixed index rules classify candidate surfaces:

| Candidate surface | Requirements, all satisfied |
|---|---|
| Water | MNDWI > 0.15; NDVI < 0.15; NIR < 0.12; SWIR1 < 0.08 |
| Vegetation | NDVI > 0.30; NDBI < 0; MNDWI < 0; not classified as water |

Indices use the original six-band L1C reflectances from Step 2. The absolute
reflectance thresholds are heuristics for this experiment, not universal
calibrated land-cover criteria. Water is excluded only where the water rule
holds at both dates; vegetation is excluded only where the vegetation rule
holds at both dates. No dilation is applied. Water-to-land and
vegetation-to-built-up candidates are not automatically excluded when their
heuristic classes differ, but mixed pixels and classification mistakes can
still remove genuine changes. Four-pixel component cleanup is reapplied after
exclusion and can additionally remove fragmented predictions.

Four new checks cover transition preservation under these rules, invalid data,
the unchanged scoring domain, and component filtering. All passed.

The scoring domain remains exactly the original valid pixels. Exclusion means
predicting no change; it does not mean ignoring those pixels. Thus removed
true positives count as false negatives. The script reproduces all original
Step 3 aggregate scores exactly before reporting the filter effect.

For the combined IR-MAD + indices + DINOv3 detector:

| Filter | Mean validation F1 | Pooled precision | Pooled recall | Pooled F1 |
|---|---:|---:|---:|---:|
| Original | 0.2480 | 0.1614 | 0.2579 | 0.1986 |
| Water only | 0.2562 | 0.1627 | 0.2579 | 0.1995 |
| Water and vegetation | 0.2625 | 0.1742 | 0.2544 | 0.2068 |

Across the three validation locations, the final filter removes 5,975
false-positive pixels and 157 true-positive pixels. This is a modest precision
gain with a small recall loss, not a generalization or SOTA claim.

Beirut is a development/training location: its F1 improves from 0.1660 to
0.4770, mainly through removal of coastal false detections. Nantes is a
validation location: its F1 improves from approximately 0.344 to 0.377.
The large Beirut improvement should not be substituted for the mean validation
result. All three validation previews are saved to avoid selecting only the
most favorable scene.

Review `RESULTS.md`, `metrics.csv`, `report.json`, and the comparison images.
The report records exact source prediction/report hashes, fixed rules, and
true/false-positive removal counts. `exclusions/<city>.npz` contains date-wise
indices, candidate class masks, persistent masks, and original validity.

NDVI reference: https://custom-scripts.sentinel-hub.com/custom-code/research/sentinel-2/ndvi/

Pause for user review before continuing to RemoteCLIP or QA.
