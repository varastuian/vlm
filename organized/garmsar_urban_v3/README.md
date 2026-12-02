# Garmsar Urban Detection V3 — CUDA + visual QA

A continuation of your V2 annual Sentinel-2 workflow (2017–2025), not a new dataset or a proven SOTA method. Run from the organized project root (`D:\Code\VLM\organized`), after extracting this folder there.

## 1. GPU setup (Windows / NVIDIA)

Your V2 log reported `Torch 2.14.1+cpu`. That build cannot use CUDA, even if a GPU is installed.

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

If CUDA is unavailable, use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) for Windows, Pip, Python and a CUDA build compatible with your NVIDIA driver. Use the command generated there in your active venv. If a CUDA wheel is unavailable for your Python version, create a separate venv with a supported Python version (e.g. 3.12 if listed). Do not uninstall a working environment before checking. Then rerun the check. Install the rest:

```powershell
python -m pip install -r garmsar_urban_v3/requirements-foundation.txt
```

`--device cuda` is the default and deliberately fails if CUDA is unavailable. `--device cpu` is an explicit alternative. `--device auto` is an opt-in fallback. XGBoost uses `tree_method=hist, device=cuda`; the code checks the trained booster's configured device. DINO and optional U-Net run on torch CUDA. RF, PCA, GeoTIFF I/O, spectral indices, map generation and other preprocessing remain CPU-based. CPU/GPU transfers and memory limits may constrain speed. See [XGBoost GPU documentation](https://xgboost.readthedocs.io/en/stable/gpu/index.html).

## 2. Run the proposed optical model

Use your existing data and local DINO checkpoint, no new model download required:

```powershell
python garmsar_urban_v3/urban_detection_v3.py --dino data/models/dinov3_vitb16 --no-unet --out data/garmsar/urban_v3_gpu
```

Defaults: GPU XGBoost, DINO PCA 32 dimensions, fixed RGB scale 0.45, 2017–2025, WorldCover 2021 reference, V2 spatial split. GPU classifier is gradient boosting, not a GPU implementation of RF. Thresholds are selected on validation across 0.05–0.98; compare spectral, texture, and DINO classifiers plus a validation-weighted score blend (not a learned per-pixel reliability model). The blend's weight on DINO is selected from 0.25, 0.5, 0.75. A single selected model and threshold are used on all years. The pretrained U-Net is optional and is omitted in the recommended command because it performed poorly in V2.

For comparison with the RF family (DINO on GPU, RF on CPU):

```powershell
python garmsar_urban_v3/urban_detection_v3.py --classifier rf --dino data/models/dinov3_vitb16 --dino-dim 16 --rgb-max 0.3 --no-unet --out data/garmsar/urban_v3_rf_compare
```

This preserves the V2 DINO PCA dimension and normalization, but V3 threshold search and fusion differ. To isolate specific changes, keep all other settings identical. Test-region results from V2 have already been examined; reuse is a development comparison, not a new untouched final test. Use separate, independent reference labels and additional cities for defensible final evaluation. A local reference can be supplied with `--reference path/to/reference.tif --reference-kind worldcover` (class 50) or `--reference-kind binary` (0/1). Default reference is fetched online. Do not treat WorldCover agreement as true expansion accuracy.

## 3. Visual QA (works on completed V2 or V3 runs)

```powershell
python -m streamlit run garmsar_urban_v3/qa_app.py
```

In the sidebar select the results folder (e.g. `data/garmsar/urban_v2_dino` or `data/garmsar/urban_v3_gpu`), and keep the annual data folder `data/garmsar/annual`. Select a date interval and enter a question. Examples:

- Where did Garmsar expand between 2017 and 2025?
- Show urban expansion in the north from 2020 to 2025.
- Highlight the largest expansion patch between 2017 and 2025.
- Show persistent urban expansion.
- Where did the city lose built-up area between 2020 and 2025?
- Show uncertain areas in 2025.
- Show built-up land in 2021.

Every supported answer contains a before/after/overlay PNG, exact area derived from the selected raster pixels, a georeferenced answer mask, and an answer JSON. Green = expansion/persistent expansion, red = candidate loss, gold = built-up/stable built-up, purple = uncertainty, cyan = unconfirmed final-year gain. Directions refer to the map footprint, not the municipal boundary. Largest patch means largest 8-connected component within the chosen scope. For persistent expansion the existing V2 rule requires all years before onset to be nonurban and all subsequent years urban, with at least two consecutive urban years, and no missing observations; the full time series is used, then onset years are filtered to the selected interval. Final-year gain is unconfirmed, and is defined relative to the full series. Not a smoothed or monotonic urban-growth model.

The QA uses deterministic map operations for supported questions. It does not identify individual buildings, semantic land-cover subclasses, causes of change, or future development. Unsupported questions produce a clear error rather than invented overlays. Existing V2 maps are read without modifying them.

### Optional local vision-language explanation

If Ollama is already installed and running, find your local vision model tag with `ollama list`; enter the exact tag in the sidebar. The VLM receives the answer image plus numeric evidence and can add a separate short explanation. Its commentary is unverified and cannot change the highlighted mask, statistics or the segmentation model. An optional Ollama query router can compare its structured plan with the deterministic plan; disagreements retain the deterministic plan. Ollama GPU placement is managed separately by Ollama (check `ollama ps`); torch CUDA does not control it. No network API key is needed for local QA. The actual VLM calls have not been tested here.

### CLI alternative (no web UI)

```powershell
python garmsar_urban_v3/visual_qa.py --results data/garmsar/urban_v2_dino --question "Where did Garmsar expand between 2017 and 2025?"
```

To enable optional commentary add `--explain-model YOUR_INSTALLED_VISION_MODEL_TAG`. Replace the placeholder with the tag from `ollama list`. Output is stored in the selected results folder under `qa/<timestamp>/` (or use `--out` with a new path).

## 4. Outputs and debugging

Main run: `debug.log`, `report.json`, `evaluation.csv`, `model_comparison.png`, `annual_area.csv`, `change_area.csv`, `persistent_area.csv`, `overview.png`, annual scores and masks, review crops, and `diagnostics.zip`. The report includes requested/actual device, PyTorch version, GPU name and total VRAM when CUDA is used, peak torch allocated VRAM (not total process GPU memory), classifier mode, DINO normalization, and selected fusion weight. DINO clipping fraction is logged per year. If a run fails send `debug.log` and `failure.json`.

QA: `answer_overlay.png`, `answer_mask.tif`, `answer.json`, and `qa.log`. Send those for unexpected highlights. The CLI/UI return computed area even if optional VLM explanation fails. Use a new output folder for each training run.

## 5. Testing and limitations

`python garmsar_urban_v3/test_v3.py` and `python garmsar_urban_v3/test_v3.py --classifier xgb` exercise the artificial dataset on CPU. They verify training, mask quality, georeferencing, persistent gain, exact raster-derived QA areas, directional filtering, and unsupported questions. Both passed here, as did synthetic DINO PCA/tiling plumbing. No CUDA GPU, full Garmsar rasters, live pretrained DINO checkpoint inference, Streamlit browser test, or live Ollama was available here. Your V2 results remain the measured real-data evidence. V3 improvements must be evaluated on real data. SAM3, SAR fusion, new independent temporal labels and genuinely adaptive per-pixel fusion remain future experiments. This version does not claim scientific novelty or accuracy improvements.
