# Step 3: frozen DINOv3 features

Current setup: local ViT-B/16 checkpoint at `dinov3_vitb16/`, CPU runtime
installed, all 14 numerical and integration checks passed. The 85,660,416
parameter checkpoint loads exactly, with no missing/unexpected/mismatched keys.
The real pretrained identical-image check returns zero temporal distance.
Measured experiment status and results are recorded in `data/research_outputs/oscd_step3/`.

The first completed ViT-B/16 run processed all 14 development locations on CPU
in approximately 305 seconds of recorded per-location processing time (model
loading and final evaluation/plotting are additional). Mean validation F1 was
0.0656 for the unchanged spectral baseline, 0.2260 for DINOv3 alone, and 0.2480
for the combined gate. Pooled F1 was 0.0551, 0.1674, and 0.1986, respectively.
Both DINO variants selected cosine threshold 0.15. Combined pooled precision
was 0.1614 and recall 0.2579, so the method remains unsuitable for reliable
automatic interpretation despite improving this baseline. The official test
locations were not evaluated.

Review [results](data/research_outputs/oscd_step3/RESULTS.md),
[Beirut comparison](data/research_outputs/oscd_step3/beirut_comparison.png), and
[Nantes comparison](data/research_outputs/oscd_step3/nantes_comparison.png) before approving
the next step. Beirut still has substantial coastal/water false detections;
Nantes shows a clearer reduction in broad appearance-change detections.

This step uses your DINOv3 ViT-B/16, with all backbone parameters frozen. It compares
DINO-only cosine-distance masks and an IR-MAD + indices + DINO gate with the
unchanged Step 2 baseline. It does not implement RemoteCLIP or QA.

## Local pretrained weights

Your downloaded checkpoint already contains `config.json`, `model.safetensors`,
and `preprocessor_config.json` in `dinov3_vitb16/`. No further download or login
is needed for this local run. Hashes identify the exact files used; the run does
not infer an unverified download revision from the folder name.

Alternatively pass `--model-dir` pointing to a legitimately downloaded
Transformers-format ViT-S/16 or ViT-B/16 checkpoint containing the config and
safetensors. The script checks
architecture and hashes the checkpoint/configuration. Raw PyTorch `.pth` files
need a separate verified loading path and are not silently interpreted as a
Transformers checkpoint. No random-weight or DINOv2 fallback is allowed.

## Environment and commands

Use the existing `.venv-grest` environment. A CPU runtime can verify the code
and run the initial experiment without the large CUDA package download:

```powershell
..\.venv-grest\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
..\.venv-grest\Scripts\python.exe -m pip install transformers==4.57.1 safetensors
..\.venv-grest\Scripts\python.exe code/research/oscd_dinov3.py --preflight
..\.venv-grest\Scripts\python.exe -m unittest discover -s scripts -p test_oscd_dinov3.py -v
..\.venv-grest\Scripts\python.exe code/research/oscd_dinov3.py --model-dir data/models/dinov3_vitb16 --device cpu
```

`code/research/requirements-dinov3-cpu.txt` records the fully pinned CPU environment used for
these checks. Install it with `python -m pip install -r code/research/requirements-dinov3-cpu.txt`
to reproduce the CPU dependency versions.

For GPU inference, CUDA 12.6 PyTorch is selected for the laptop's NVIDIA driver
566.07; replace a CPU build explicitly with the matching wheel:

```powershell
..\.venv-grest\Scripts\python.exe -m pip install --force-reinstall torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
..\.venv-grest\Scripts\python.exe -m pip install transformers==4.57.1 safetensors
..\.venv-grest\Scripts\python.exe code/research/oscd_dinov3.py --preflight
..\.venv-grest\Scripts\python.exe -m unittest discover -s scripts -p test_oscd_dinov3.py -v
..\.venv-grest\Scripts\python.exe code/research/oscd_dinov3.py
```

The run defaults to CUDA and fails explicitly if CUDA is unavailable. Use
`--device cpu` for an intentional CPU run. No pretrained model or dataset is
uploaded to an external inference service. Downloads and authentication use
Hugging Face; model inference is local.

## Method and interpretation

The frozen split remains 11 development locations, 3 validation locations, and
10 unprocessed official test locations. The script checks split disjointness
and official membership before opening images or labels. Test metadata from
the inventory is used only to enforce exclusion.

The local ViT-B has 768-dimensional features, 12 attention heads, 12 layers,
16-pixel patches, and 4 register tokens. No Sentinel-2-specific training has
been performed here. RGB reflectances are clipped to
[0, 0.3], divided by 0.3, and normalized with ImageNet mean/std. This fixed
transform is identical for both dates and all locations, with no label-derived
color tuning. It is an adaptation for Sentinel-2 inputs, not the manufacturer's
claim of an optimal Sentinel-2 preprocessing recipe.

Native 128 x 128 tiles, stride 96, are bilinearly interpolated to 256 x 256
model inputs. Each date is forwarded separately with inference mode. CLS and
four register tokens are discarded; L2-normalized patch features provide
`1 - cosine_similarity` temporal evidence. Patch distances are interpolated
back to native tile size and blended over overlapping tiles with positive Hann
weights. Uneven image sizes and small images are covered without cropping out
the edges. The interpolation adds no spatial information. At this input scale,
token centers are spaced by 8 original pixels (nominally 80 m); the effective
feature receptive field is broader. Precise small-building outlines should
not be inferred from the upsampled feature heatmap.

The Step 2 IR-MAD/spectral thresholds are reused without retuning. DINO-only
and fused methods choose separate cosine thresholds from
{0, .02, .05, .10, .15, .20, .30, .40, .60, .80} by mean per-location validation
F1. Zero is a near-disabled gate candidate, while identical features still
produce no change. All methods retain the fixed 4-pixel, 8-connected component
filter. The fused gate can reject baseline detections but cannot recover pixels
already missed by the baseline. This is an initial frozen-feature diagnostic,
not a trained semantic decoder or a final optimal fusion method.

Reported results are validation-selected development metrics. Do not call them
final test results or evidence of superiority to SOTA. If the extra feature
fails to help, report that result. Semantic urban growth still requires
verified transition labels; cosine distances do not supply those labels.

## Artifacts and status

`data/research_outputs/oscd_step3/setup_status.json` records dependency/weight availability.
It explicitly says no predictions were generated by preflight. Preflight does
not establish that a full checkpoint passes loading/inference checks.

Only after actual authorized pretrained inference succeeds are `report.json`,
`metrics.csv`, `validation_search.csv`, `RESULTS.md`, masks, and Beirut/Nantes
comparison previews generated. The report records SHA-256 hashes for config,
weights, code, and the Step 2 report; selected thresholds; runtime; peak CUDA
allocation; and limitations. Score caches include input and extraction metadata
hashes so changed inputs/checkpoints cannot silently reuse old evidence.

The tests use synthetic data and mocked feature extraction where indicated.
Passing those tests does not demonstrate actual pretrained DINOv3 performance.

During initial setup, the 2.5 GB CUDA wheel download stalled and was stopped.
The smaller CPU wheel is used for code verification. Incomplete CUDA download
chunks under `data/wheels/torch_cuda_chunks/` are download cache only; they
are not an installed GPU runtime. Preflight reports actual CUDA availability.

Official sources:

- https://github.com/facebookresearch/dinov3
- https://huggingface.co/docs/transformers/model_doc/dinov3
- https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m

Pause for user validation after reviewing measured Step 3 results, before
adding RemoteCLIP or QA.
