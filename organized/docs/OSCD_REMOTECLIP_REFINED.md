# Region-focused interpretation experiment

Completed on all 2,834 regions. Global encoder outputs matched the original
run exactly at every location, and detection masks remained unchanged. The raw
mask-focused classifier did not improve the water-index consistency diagnostic:
contradictions increased from 4,178 to 4,731 across both dates. The useful
refinement is the explicit index-backed fallback and abstention, not evidence
that modified pooling improved semantic classification. Its zero contradiction
count is guaranteed by the rule and is not an accuracy result.

For the largest Beirut candidate, the original crop labels were water at both
dates. The exact region has 91% water-index support before and approximately
0% afterward; the refined result is a possible water-to-land transition with
the land type unresolved. The run identifies 61 such transition hypotheses,
not 61 verified construction events. Semantic accuracy remains unmeasured.

Run using the existing RemoteCLIP CPU environment and completed Step 4 outputs:

```powershell
..\.venv-grest\Scripts\python.exe -m unittest discover -s scripts -p test_oscd_remoteclip_refine.py -v
..\.venv-grest\Scripts\python.exe code/research/oscd_remoteclip_refine.py --device cpu --batch-size 8
..\.venv-grest\Scripts\python.exe code/research/plot_semantic_example.py --city beirut
```

Original detection masks and `data/research_outputs/oscd_step4/` are retained unchanged. New
results are written to `data/research_outputs/oscd_step4_refined/`. This experiment changes
interpretation only. It does not train the detector, load another checkpoint,
or evaluate the official test locations.

## Changes

1. Use the exact changed component to focus RemoteCLIP's attention pooling.
   The same RGB context crops, preprocessing, frozen RN50 encoder, text prompts,
   and projection weights are retained. Native component masks are mapped to
   the final 7 x 7 feature grid by area averaging. The pooled query is weighted
   by region coverage; attention keys receive log-coverage bias, and zero-mask
   cells cannot contribute directly. An all-one mask reproduces the original
   pooling exactly. CNN receptive fields still contain surrounding context, so
   this does not perfectly isolate an object or recover missing image detail.
2. Measure water and vegetation support inside the exact changed pixels at
   each date. The existing fixed Step 3 index rules are reused without searching
   semantic labels or changing their thresholds. The crop background is not
   included in these fractions.
3. Preserve distinct sources of evidence. The report stores original context
   rankings, experimental focused rankings, within-region index fractions, and
   the resulting evidence-checked hypothesis separately.
4. Prefer an unresolved land class over an unsupported confident label. Low
   water/vegetation support does not imply buildings. Same-class changes remain
   unresolved; possible water-to-land or vegetation-to-nonvegetated transitions
   are not automatically described as construction.

## Evidence rules and limitations

A surface gets the label `water` or `vegetation` only if at least 70% of region
pixels support the corresponding index rule. If both support fractions are
below 20%, a focused built-up/bare-ground/paved-surface hypothesis is retained
only with a top-two cosine margin of at least 0.02. Otherwise the class is
`land_surface_unresolved`. Mixed evidence produces `mixed_surface_unresolved`.
All these thresholds are heuristic, not calibrated confidence guarantees.

The water-index contradiction diagnostic counts water labels with less than
20% water-index support, at both dates. It is a consistency diagnostic, not
semantic accuracy. The evidence-checked method has zero such contradictions
by construction; this must not be advertised as an accuracy improvement.
The raw focused method can perform worse than the original global classifier.
The report preserves that outcome instead of hiding it behind the index gate.

Actual semantic accuracy remains unmeasured because no verified semantic
before/after labels were present in the review CSV. Index-supported surfaces
and transition hypotheses still require independent review. Shadow, seasonal,
mixed-pixel, and L1C radiometry errors can affect the index rules.

## Verification and review

Seven new checks cover all-one pooling equivalence, exclusion of outside feature
cells, mask validation, region-only index statistics, conservative abstention,
and transition naming. They pass. During the real run, the simultaneously
computed global embeddings must match the original Step 4 embeddings within
1e-5; this isolates the pooling intervention from encoder/preprocessing changes.
Original cache keys, region IDs, bounding boxes, and source mask hashes are
checked before annotation.

Review `RESULTS.md`, `report.json`, `regions.json`, `semantic_review.csv`, and
the four comparison galleries. Each gallery uses the same six largest regions
as Step 4, selected by area without reference-label correctness. The new CSV
has separate old/focused/evidence-checked labels and blank verified-label fields.
Keep a reviewed copy under a separate filename before regenerating artifacts.

All regions remain hypotheses. Pause for user review before QA.
