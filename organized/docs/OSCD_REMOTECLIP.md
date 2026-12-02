# Step 4: RemoteCLIP semantic context hypotheses

Completed: all 2,834 regions were annotated, with 1,962 flagged as ambiguous.
The previews show clear context-label errors, including water dominating land
change crops. This zero-shot setup is not ready to supply verified facts to QA.
The filtered detection masks and mean binary validation F1 (0.2625) are unchanged.
No semantic accuracy or SOTA improvement is claimed. All 25 numerical and
integration checks passed; official test locations were not evaluated.

This stage annotates the existing filtered candidate regions with per-date
context labels. It does not change the detection masks, train a model, or
implement question answering. Semantic accuracy cannot be measured from OSCD's
binary change masks alone. The same-class result at both dates means the
structural change is unresolved; it does not establish no change.

## Reproduce

Use `.venv-grest`, with the pinned CPU environment in
`code/research/requirements-remoteclip-cpu.txt`. A matching CPU torchvision build is included.
For an existing Step 3 environment, the installation sequence is:

```powershell
..\.venv-grest\Scripts\python.exe -m pip install torchvision==0.21.0+cpu --index-url https://download.pytorch.org/whl/cpu
..\.venv-grest\Scripts\python.exe -m pip install open_clip_torch==2.32.0
hf download chendelong/RemoteCLIP RemoteCLIP-RN50.pt --revision bf1d8a3ccf2ddbf7c875705e46373bfe542bce38 --local-dir data/models/remoteclip
..\.venv-grest\Scripts\python.exe -m unittest discover -s scripts -p test_oscd_remoteclip.py -v
..\.venv-grest\Scripts\python.exe code/research/oscd_remoteclip.py --device cpu --batch-size 8
```

The authors' public RN50 checkpoint is loaded strictly with `weights_only=True`.
There are no missing/unexpected keys and all 102,007,137 parameters are frozen.
Hugging Face cache verification checked the downloaded checkpoint against the
pinned revision. The RN50 file SHA-256 is
`11657d33a87fc197e19a7654a76a632415ebea42feb8a61025ef389f8990c0f9`.
Other model variants are not needed or downloaded. Inference is local.

## Candidate extraction and image inputs

All 8-connected components in the filtered IR-MAD + indices + DINOv3 masks are
annotated, without choosing candidates using reference labels. There are
2,834 components across the 14 development locations. Component IDs, bounding
boxes, centroids, and areas are stored in pixel coordinates. No geographic
direction or physical area is inferred from an unverified transform.

Each region gets the same square context bounds at both dates: component
extent plus 8-pixel context, with minimum side 32 native pixels. Squares are
shifted inside the raster when possible; edge padding is used only if a square
is larger than an image dimension. This avoids long artificial repeated strips
for ordinary components near image boundaries. The mask is not supplied as
land-cover truth to the classifier.

RGB is B04/B03/B02, clipped to reflectance [0, 0.3] and mapped to uint8. The
authors' documented OpenCLIP model creation pattern supplies the preprocessing:
bicubic resize, center crop to 224, and CLIP-specific normalization. Square
context inputs avoid dropping part of the region during center crop. Enlarging
the input adds no ground detail, and crop context can dominate a tiny changed
object. The exact preprocessing and activation (GELU in OpenCLIP 2.32.0) are
recorded in the report, rather than assumed from the architecture name.

## Semantic labels and interpretation

Seven task-specific context classes are tested: built-up, vegetation, water,
bare ground, agriculture, paved surface, and mixed land cover. Three fixed text
prompts per class are encoded, normalized, averaged, and normalized again.
Image embeddings are compared to these class vectors with cosine similarity.
These scores and top-two margins are not calibrated probabilities.

The report preserves all class scores and the top three labels for each date.
A margin below 0.02, a changed-region/context fraction below 0.01, or a mixed
context label triggers an ambiguity flag. These thresholds are initial review
heuristics, not validated uncertainty estimates. Every label requires human
verification, including labels without an ambiguity flag.

Possible built-up gain/loss requires both a compatible context-label
transition and signed NDVI/NDBI corroboration from the changed pixels. These
are hypotheses, not construction/demolition ground truth. Same context labels
remain unresolved. The source masks are never vetoed by a RemoteCLIP result.

## Artifacts to review

In `data/research_outputs/oscd_step4/`:

- `regions.json`: every candidate, geometry, before/after class rankings,
  spectral differences, interpretation hypothesis, and review flags.
- `semantic_review.csv`: all candidates with blank `verified_before_class`,
  `verified_after_class`, `verified_transition`, and `review_notes` columns.
  Save your completed review under a new filename: the generator writes a
  fresh CSV when rerun.
- `<city>_semantic_review.png`: before/after crops and highlighted candidate
  masks for the six largest regions in Beirut and each validation location.
  Area-only selection is fixed, not chosen using correctness or labels.
- `embeddings/<city>.npz`: normalized image embeddings and cache keys covering
  source inputs/masks, code, checkpoint, preprocessing, prompts, and versions.
- `report.json` and `RESULTS.md`: provenance, complete region coverage,
  interpretation/ambiguity counts, and limitations. Semantic accuracy remains
  null until independent semantic annotations are available.

The original detection masks are hash-checked before and after annotation.
Binary validation metrics are inherited unchanged. Official test locations are
excluded before image and label loading. The checks exercise crop coverage,
source-pixel preservation, cosine ranking, ambiguity behavior, and unresolved
same-class changes; they do not establish semantic prediction accuracy.

Additional diagnostics: the authors' public airport reference image ranked the
airport text above forest/water/agriculture alternatives, confirming a basic
image-text alignment sanity check. This does not validate Sentinel-2 semantics.
A separate GELU/QuickGELU text-activation diagnostic using the cached visual
embeddings retained strong water-label dominance under both choices; without
semantic reference labels it cannot establish an accuracy ranking. The main
run retains the authors' documented model-creation recipe.

The cache representation was corrected to remove incidental function memory
addresses from preprocessing metadata. Existing cache input keys were verified
and embedding bytes preserved during rekeying; `cache_migration.json` records
that change. A subsequent run reused all 14 caches. The original inference
report is retained as `report_initial_inference.json`.

Review the labels and mark corrections in the CSV before using them as facts
in QA. The next stage can build question-to-region selection and overlays,
with geographic directions enabled only after coordinate mapping is verified.

Official references:

- https://github.com/ChenDelong1999/RemoteCLIP
- https://huggingface.co/chendelong/RemoteCLIP

Pause for user validation after this stage.
