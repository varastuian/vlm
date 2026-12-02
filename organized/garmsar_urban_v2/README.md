# Garmsar Urban Detection V2

Detect built-up land first, then track candidate urban expansion from the nine annual Sentinel-2 summer composites (2017–2025). The script is designed for the organized project, not the discarded workspace. No satellite imagery or weights are bundled; reuse your local assets. Do not delete the older research.

## Quick start (Windows PowerShell)

Extract the ZIP so `garmsar_urban_v2/` sits beside your project's `code/`, `data/`, and `reference/`. Open PowerShell at the project root. Use your existing Python environment (Python 3.10–3.12 recommended for model dependencies). Install the foundation requirements only if needed. For NVIDIA GPU use your already-working CUDA PyTorch installation or the appropriate CUDA wheel from https://pytorch.org/get-started/locally/; the script can also use CPU.

```powershell
python -m pip install -r garmsar_urban_v2/requirements.txt
python -m pip install -r garmsar_urban_v2/requirements-foundation.txt
```

**First run (recommended): RF spectral, RF texture, pretrained U-Net and equal-weight fusion.**

```powershell
python garmsar_urban_v2/urban_detection_v2.py --data data/garmsar/annual --out data/garmsar/urban_v2_base
```

**Second run: same models plus DINOv3 features and a DINO fusion candidate.** Your project inventory lists this checkpoint already. No Hugging Face login/download required if the local model is complete.

```powershell
python garmsar_urban_v2/urban_detection_v2.py --data data/garmsar/annual --dino data/models/dinov3_vitb16 --out data/garmsar/urban_v2_dino
```

If the U-Net is under a different location, pass `--unet data/models/final_model.pth`. Use `--no-unet` for CPU-friendly RF-only testing (no torch needed unless DINO enabled), or `--unet-only` for reference-free pretrained inference with threshold 0.5. The latter produces no accuracy metrics. To test fewer years, e.g. `--first 2020 --last 2022`, include the training year 2021. `--device cpu` is supported. Choose a new `--out` for every run; nonempty output folders are refused to protect previous results.

For the first RF comparison, the script reads the ESA WorldCover 2021 tile from the same public source used by your December script. A network connection is needed. If it fails, provide the local categorical GeoTIFF, e.g. `--reference "D:/data/ESA_WorldCover_10m_2021_v200_N33E051_Map.tif"`. The reference is aligned using nearest-neighbor sampling; the output `reference_2021_grid.tif` can be reused as the `--reference` for future runs. For an independently labeled binary mask use `--reference-kind binary --reference path/to/mask.tif` (0 nonurban, 1 built-up; 255 nodata; do not declare 0 nodata). Reference must correspond to `--train-year` (default 2021).

## What is implemented

1. Validate all 11 band names, grid, scale/offset and annual configuration. Read observation-count rasters; default minimum 5. Invalid pixels remain nodata, not nonurban.
2. RF spectral baseline: 11 reflectance bands + NDVI, NDBI, BSI, MNDWI. RF texture adds mask-aware optical edge density, local NIR variation and edge support. The original December radar-edge agreement is not reused as-is because these are optical composites.
3. Frozen U-Net: recovered architecture, strict checkpoint load, 15 channels (11 bands + NDVI/NDTI/NDVIre/MNDWI), 300px overlapping tiles, deterministic eval/dropout off. Binary score is sum of residential/nonresidential softmax scores. Per-tile min-max normalization reproduces the recovered input recipe; optional `--unet-norm scene` is a separate experiment, not a guaranteed improvement.
4. Optional frozen DINOv3: your local ViT/16 checkpoint, 128px native tiles with stride 96, 256px model input, fixed RGB stretch and normalization from archived OSCD. Use per-date patch tokens, not bitemporal cosine-change thresholds. PCA reduces token features to 16 dimensions, fitted only on 2021 training-region tiles, and reused across years. No fine-tuning. Upsampling is interpolation, not new sensor detail.
5. Train RF classifiers on WorldCover class 50 versus other valid classes in western region; tune threshold and choose best candidate by validation F1 in central region; report separate eastern spatial holdout. Default 64px buffer on each side of split boundaries. Training samples capped at 30k per class (balanced), seed 19. If a split lacks one class, the program stops rather than reporting misleading metrics. Consider alternate documented spatial splits or smaller gap only before evaluating; do not tune based on test metrics. This is one spatial split within one city, not independent cross-city validation.
6. Apply same chosen classifier and threshold to all annual composites. Other candidates' score rasters are retained. Pairwise change is computed only where both dates are valid. Persistence is deliberately strict: all prior observed years nonurban, all subsequent years urban, complete annual history, at least two consecutive positive years. Final-year-only gain is provisional. Reversals or missing history are not silently filled. Real expansion can be missed by this conservative rule.
7. Review queue with before/after RGB crops, uncertainty/disagreement and persistence statistics. No VLM API call, no automatic training labels. Use the queue for human or VLM review; a suggested prompt is in `review_prompt.md`.

## Outputs and debugging

| File | Contents |
|---|---|
| `overview.png` | Before/after built-up, transitions, common-footprint urban area curve |
| `model_comparison.png` | Reference, spatial split, candidate model masks |
| `evaluation.csv` | Validation and test precision/recall/F1/IoU/AP, counts, bare-soil proxy false-positive rate |
| `report.json` | Thresholds, chosen model, configuration, QA stats, model hashes, metrics, area |
| `debug.log` | Progress, band statistics, class counts, feature importances, selected model, errors |
| `classifiers.joblib` | RF weights, feature names, DINO PCA when enabled |
| `YEAR/urban.tif` | 0 nonurban, 1 built-up, 255 invalid |
| `YEAR/*_score.tif` | Candidate scores (not calibrated probabilities) |
| `YEAR/uncertain.tif`, `disagreement.tif` | Threshold proximity, constituent-model disagreement |
| `annual_area.csv` | Total and common-valid-footprint candidate urban area in km² |
| `change_YEAR_YEAR.tif` | 0 stable nonurban, 1 stable built-up, 2 candidate gain, 3 candidate loss, 255 invalid |
| `change_area.csv` | Pairwise common coverage, gain, loss, net change |
| `persistent_gain_year.tif` | 0 no confirmed candidate onset, year for persistent candidate, 65535 incomplete history |
| `provisional_last_year.tif` | 1 last-year-only gain, 0 other, 255 incomplete history |
| `review/` | Ranked candidate crops and regions.json |
| `diagnostics.zip` | Logs, report, CSVs, and PNGs (no weights or GeoTIFFs) |

**Send `diagnostics.zip` after each successful run.** On failure send `debug.log` and `failure.json`. If the reference coverage/split fails, send those logs; do not delete the previous work.

## Tests and scope

`python garmsar_urban_v2/test_v2.py` runs a synthetic RF pipeline. `python garmsar_urban_v2/test_v2.py --checkpoint reference/urban_segmentation/models/final_model.pth` additionally executes the actual archived U-Net and exercises DINO PCA/tiling with artificial tokens. The latter test passed in the development container. See TEST_RESULTS.txt. The actual Garmsar GeoTIFFs, remote WorldCover read, CUDA, and pretrained DINO inference were not available for live verification in that environment.

WorldCover is a proxy label product, not locally validated truth. Metrics are agreement with that product on a spatial holdout, not independent urban or expansion accuracy. The model does not calculate administrative city boundaries, building instances or population; it maps built-up land. Urban area may include roads/industrial surfaces depending on the reference definition. Annual expansion requires time-matched independent reference labels to validate. SAM3, SAR and automatic VLM training are deliberately deferred until the optical baseline is evaluated; this version is not a proven novel method or SOTA. It implements the full optical segmentation-to-expansion workflow, not every research component.

## Source reuse

- `superseded_workspace/urban_local.py`: recovered U-Net architecture and preprocessing; upstream https://github.com/lleviraz/urban_segmentation.
- `analyze_december.py`: RF and mask-weighted edge density concept, WorldCover tile source.
- `analyze_changes.py`: candidate transition and temporal persistence concept.
- `scripts.rar/oscd_dinov3.py`: fixed RGB normalization, local checkpoint validation, overlapping windows.
- `scripts.rar/probe_frozen_change_features.py` and `prepare_training_review.py`: training-only transformations and review workflow; no transfer of OSCD region labels to built-up segmentation.
- `download_city_timeseries.py`: harmonized unit-reflectance contract and observation count raster.
