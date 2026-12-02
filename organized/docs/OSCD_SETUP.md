# Step 1: Sentinel-2 dataset setup

Environment: `.venv-grest` (Python 3.12). Dataset: `data/OSCD`.

Original dataset source: https://rcdaudt.github.io/oscd/

Reproduce the setup in PowerShell:

```powershell
py -3.12 -m venv ..\.venv-grest
..\.venv-grest\Scripts\python.exe -m pip install -r code/research/requirements-oscd.txt
..\.venv-grest\Scripts\python.exe code/download_oscd.py
..\.venv-grest\Scripts\python.exe code/research/inspect_oscd.py
```

The download script retains the official images and labels in separate folders,
checks ZIP integrity, and records download URLs and SHA-256 hashes in
`data/OSCD/download_manifest.json`. These are locally computed hashes, not
independently published checksums. Interrupted image downloads can reuse
completed byte-range chunks. The image archive size is checked against the
official mirror's observed Content-Length (512716711 bytes).

The inspection script checks all 24 locations, their official 14/10 train/test
label split, 13 registered bands per date, raster dimensions, and agreement
between TIFF and binary PNG labels. It records the actual label encoding rather than
assuming all nonzero TIFF pixels mean change. The downloaded TIFF masks may
use 1 for unchanged and 2 for changed, despite the archive README describing
0/1. Binary PNG references use 0/255 (RGB/RGBA references are converted to grayscale).
The TIFF changed value was confirmed against these binary references. Aguasclaras
has a nonbinary PNG visualization; its original 1/2 TIFF is used as the label,
and the inspection report explicitly records the skipped PNG comparison.

Inspect `data/research_outputs/oscd_step1/dataset_preview.png`: Beirut before/after RGB,
original binary ground truth, and the same ground truth overlaid in red.
This is a data inspection image, not a model prediction. One shared display
stretch is applied to both dates; source rasters are unmodified.

Detailed inventory: `data/research_outputs/oscd_step1/dataset_report.json` and
`data/OSCD/locations.json`. The report records whether registered imagery
includes CRS metadata. Pixel alignment alone does not establish a geographic
coordinate mapping; geographic QA will need verified spatial metadata.

No model training, threshold tuning, validation-split selection, DINOv3,
RemoteCLIP, or question-answering execution is included in this step.
The test locations are inventoried for file/label integrity only. The example
preview comes from a training location. Before developing the detector,
reserve whole training locations for validation and freeze that split.

Dataset labels are distributed under CC BY-NC-SA; retain the original README
and cite Daudt et al., "Urban Change Detection for Multispectral Earth
Observation Using Convolutional Neural Networks," IGARSS 2018.

Next step, after user validation: a binary-change baseline using IR-MAD and
spectral indices, with its predictions compared against reference masks.

## Step 2: IR-MAD and spectral-index baseline

```powershell
..\.venv-grest\Scripts\python.exe -m pip install -r code/research/requirements-oscd.txt
..\.venv-grest\Scripts\python.exe -m unittest discover -s scripts -p test_oscd_baseline.py -v
..\.venv-grest\Scripts\python.exe code/research/oscd_baseline.py
```

This step processes the 14 original training locations only. The fixed
validation locations are `abudhabi`, `beihai`, and `nantes`. The remaining
11 are development/training locations. No imagery or labels from the 10
official test locations are opened by this script. The split is recorded in
`data/OSCD/development_split.json`; the script refuses to replace a different
existing split. This is a location holdout within a small benchmark, not a
claim of broad city-level generalization or globally independent geography.

Inputs are B02/B03/B04/B08/B11/B12 from the registered image folders. The
original L1C digital numbers are divided by 10000 without clipping bright
values or applying L2A corrections. B11/B12 were resampled by the dataset
authors from native 20 m resolution to the shared 10 m pixel grid. Valid
pixels have finite, strictly positive values in all six bands on both dates.
No cloud/shadow mask is available in this baseline; illumination, clouds,
seasonality, and residual registration can cause false detections. Invalid
pixel coverage and excluded ground-truth changes are recorded, not counted
as correct predictions.

IR-MAD fits weighted canonical correlation analysis separately to each
unlabeled image pair (up to 50000 sampled valid pixels, seed 0, at most 200
iterations). The initial 30-iteration limit was increased after a training-location
convergence check showed it was insufficient; initial-run metrics are retained
with an `_initial_30_iterations` suffix. This unsupervised per-pair fit is part of inference, not training
on change masks. The implementation regularizes covariance matrices, estimates
actual MAD component variances, and records convergence diagnostics. Its
chi-square tail is a nominal significance measure, not a calibrated probability
of physical change. No learned building or growth classifier is present.

Two methods are compared:

- IR-MAD: nominal alpha in {0.0001, 0.001, 0.01, 0.1}.
- IR-MAD + indices: the same significance gate AND a minimum change in the
  maximum absolute NDVI/NDBI/MNDWI difference. The index threshold grid is
  {0, 0.05, 0.1, 0.2}; zero explicitly allows the spectral gate to be disabled.
  If zero wins, there is no measured benefit from adding the gate.

Both methods remove 8-connected components smaller than 4 pixels using one
predeclared setting. NDVI=(NIR-red)/(NIR+red), NDBI=(SWIR1-NIR)/(SWIR1+NIR),
MNDWI=(green-SWIR1)/(green+SWIR1). Signed index differences are retained in
the evidence files; binary change alone does not identify urban growth.
There is no smoothing, histogram matching, or land-cover-specific veto.

Each method's thresholds maximize mean per-location validation F1, with ties
preferring a stricter alpha and then a larger index threshold. Reported
validation scores therefore select the method's thresholds and are optimistic
development results. Keep the final test set for a later frozen comparison.
The output includes micro metrics pooled over valid pixels and macro F1/IoU
with equal weight per location. There is no boundary dilation or label
tolerance in these pixelwise scores.

Artifacts in `data/research_outputs/oscd_step2/`:

- `beirut_comparison.png`: development-location before/after, ground truth,
  change evidence, both predictions, overlay, and false-positive/negative map.
- `nantes_comparison.png`: equivalent validation-location visualization.
- `metrics.csv`: per-location precision, recall, F1, IoU, and confusion counts.
- `validation_search.csv`: all threshold candidates and validation results.
- `report.json`: selected thresholds, split, runtime, coverage, convergence,
  code hash, aggregate metrics, and limitations.
- `evidence/<location>.npz`: IR-MAD statistic, signed delta indices, validity.
- `<location>_irmad.png` and `<location>_irmad_indices.png`: binary masks,
  with 255 indicating detected change and 0 indicating no detected change.
  Consult the validity array to distinguish invalid pixels from no-change.

All output maps are in pixel coordinates. They are not GeoTIFFs with an
invented transform. No DINOv3, RemoteCLIP, or language model is loaded in
Step 2. Review the measured baseline before approving the next step.

Method reference: Nielsen, "The Regularized Iteratively Reweighted MAD Method
for Change Detection in Multi- and Hyperspectral Data," IEEE TIP 2007,
https://doi.org/10.1109/TIP.2006.888195.
