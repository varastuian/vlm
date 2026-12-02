# Garmsar urban expansion — v1

A local Python command-line prototype for two already-preprocessed Sentinel-2 multispectral GeoTIFFs. It maps built-up surfaces independently with one shared Random Forest and detects non-built to built-up transitions. No satellite download or VLM/API is required. Recommended Python 3.11 or 3.12. This is not a validated urban map or a trained foundation model.

## 1. Run the baseline

```powershell
python -m pip install -r requirements.txt
python urban_expansion.py --t1 garmsar_2020.tif --t2 garmsar_2025.tif --out results_base
```

Input images must have the same projected CRS (Garmsar: UTM 39N), extent, pixel grid, band set and surface-reflectance calibration; preferably same season and cloud-free. Metadata alignment is not a guarantee of actual co-registration. The script refuses mismatched grids rather than silently resampling. B02, B03, B04, B08 and B11 are mandatory; additional recognized Sentinel-2 bands are used. SCL, if present, excludes cloud/shadow, snow, invalid and unclassified pixels; otherwise pre-mask these yourself. Nodata must be encoded in raster metadata or its mask. No SAR required for v1.

The script reads band names from GeoTIFF descriptions. If these are missing, specify the **actual** order, not a guessed order. Example for the common 12-band L2A stack followed by SCL:

```powershell
python urban_expansion.py --t1 garmsar_2020.tif --t2 garmsar_2025.tif --bands B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12,SCL --scale 10000 --out results_base
```

Remove SCL from the list only if your file does not contain it. For float reflectance, use `--scale 1`. For raw products that require an additive correction, use `--offset` in reflectance units; check the product metadata (do not blindly assume zero offset). Automatic scale inference is heuristic. NDBI uses SWIR1 and NIR; the resampled SWIR does not gain native spatial resolution. Baseline uses the available spectral bands, NDBI, NDVI, BSI, MNDWI and local red-band texture. Thresholds and RF parameters are initial defaults, not optimized for Garmsar.

## 2. Optional DINOv3 and SAM3

Install the additional packages; for GPU, choose the compatible PyTorch CUDA build from https://pytorch.org/get-started/locally/ . Approve both model licenses/access requests on Hugging Face and log in (`hf auth login`). Models are loaded only if requested; a download or GPU error is logged and stops the run rather than silently skipping the model.

- https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m
- https://huggingface.co/facebook/sam3

```powershell
python -m pip install -r requirements-foundation.txt
hf auth login
python urban_expansion.py --t1 garmsar_2020.tif --t2 garmsar_2025.tif --dino --out results_dino
python urban_expansion.py --t1 garmsar_2020.tif --t2 garmsar_2025.tif --dino --sam --out results_full
```

Repeat the actual `--bands`, scale and offset options if needed. DINO: frozen satellite RGB encoder, overlapping 128-pixel tiles, 384-pixel encoder input, patch embeddings reduced to 16 dimensions using a fixed random projection. SAM3: frozen text-prompt mask confidence feature, default `built-up urban area`, configurable with `--sam-prompt`. SAM3 additionally supports pseudo-positive seeds in agreement with spectral features; absence of a SAM detection is not treated as proof of non-urban land. Both are experimental at Sentinel-2 resolution. The baseline is tested locally; the foundation branches are implemented against the documented APIs but their checkpoints were not downloaded or executed here. GPU recommended; large areas can require substantial memory. Start with a small city crop.

## 3. Training and real evaluation

Without reference masks the script trains one RF on high-confidence **heuristic pseudo-labels** from both dates. Bare soil can pass the rules, especially around Garmsar. No manual labeling is necessary to run, but the results are exploratory. If seeds are inadequate, the script stops rather than inventing a training class. No F1/IoU is printed without external reference masks.

Better: export date-matched built-up reference masks (e.g., Dynamic World confident class labels; built class is 6 in the original product, convert to 1, confident non-built to 0, uncertain to 255) or independently verified higher-resolution labels. https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1 . A reference product is imperfect and can share Sentinel-2 data lineage. Train on a subset and reserve spatially separate blocks for evaluation. OSCD's binary urban change mask is **not** a per-date built-up mask or necessarily expansion truth.

```powershell
python urban_expansion.py --t1 garmsar_2020.tif --t2 garmsar_2025.tif --train-t1 train_2020.tif --train-t2 train_2025.tif --eval-t1 eval_2020.tif --eval-t2 eval_2025.tif --out results_validated
```

All masks must be aligned single-band GeoTIFFs: 0 non-built, 1 built, 255 unknown; evaluation locations must not overlap training locations on either date. `--eval-expansion` optionally accepts a true directional expansion mask using the same encoding; otherwise if both evaluation masks exist expansion reference is derived from them. Only one train mask is needed if both classes are represented. Use the same reference masks for each ablation: baseline, +DINO, +SAM, +both. The pseudo-label mode changes seeds when SAM is enabled, so use fixed reference training masks to isolate feature effects. In all cases, within-city evaluation is not cross-city generalization.

## 4. Outputs to inspect and send back

- `debug.log`: arguments, grids, band stats, seed counts, feature importance, prediction and gain diagnostics, exceptions, timings.
- `report.json`: predicted areas in km², evaluation metrics if reference provided, and run settings.
- `preview.png`: two RGB images, built-up overlays, transitions, low-confidence map.
- `urban_t1.tif`, `urban_t2.tif`: 0 non-built, 1 built, 255 unknown.
- `probability_t*.tif`: RF scores, not calibrated uncertainty.
- `transitions.tif`: 0 stable non-built, 1 stable built, 2 raw expansion, 3 raw loss, 255 unknown.
- `expansion.tif`: 0 not expansion, 1 expansion after connected-component filtering (default 4 pixels), 255 unknown. `--min-pixels 0` disables filtering.
- `uncertainty.tif`: heuristic near-0.5 RF score for either date, not calibrated. `--threshold` controls built-up classification (default .5).
- `training_seeds_t*.tif`, index maps, optional SAM priors, and `urban_model.joblib`.

Area statistics compare only common valid pixels, with loss and gain separately; grid-based projected area is approximate. Raw transition map retains tiny gains even when filtered expansion removes them. Neither model nor two observations can establish persistent urban growth without validation. VLM interpretation/teacher training and SAR fusion are intentionally deferred until this baseline works.

**Send back `debug.log`, `report.json`, `preview.png`, and actual band order/scale if the results look wrong.** No need to send the original large GeoTIFFs initially.

## Verification

The core pipeline passed a synthetic two-date GeoTIFF smoke test with known expansion, including raster outputs, plots, area accounting and reference metrics. This only establishes software behavior on easy simulated inputs, not accuracy in Garmsar. DINO/SAM live execution remains untested.
