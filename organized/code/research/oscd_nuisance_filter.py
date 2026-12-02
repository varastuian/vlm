"""Compare persistent water/vegetation exclusions using cached Step 3 masks.

No DINO inference or threshold retuning; no official test images/labels read.
Excluded pixels remain in the scoring domain, so removed true changes become FN.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from oscd_baseline import ROOT, DATA, MIN_PIXELS, aggregate, counts, indices, load_pair, metrics
from oscd_dinov3 import METHODS, development_records, sha256, write_csv

SOURCE = ROOT / "data" / "research_outputs" / "oscd_step3"
OUT = ROOT / "data" / "research_outputs" / "oscd_step3_filtered"
MODES = ("original", "water_filtered", "water_vegetation_filtered")


@dataclass(frozen=True)
class FilterRules:
    water_mndwi_min: float = 0.15
    water_ndvi_max: float = 0.15
    water_nir_max: float = 0.12
    water_swir1_max: float = 0.08
    vegetation_ndvi_min: float = 0.30
    vegetation_ndbi_max: float = 0.0
    vegetation_mndwi_max: float = 0.0


def persistent_masks(before, after, valid, rules=FilterRules()):
    if before.shape != after.shape or before.shape[:-1] != valid.shape or before.shape[-1] != 6:
        raise ValueError("Expected matching six-band images and validity mask")
    if not np.isfinite(before[valid]).all() or not np.isfinite(after[valid]).all():
        raise ValueError("Nonfinite reflectance on valid pixels")
    dates, details = [], {}
    for date, image in enumerate((before, after), 1):
        index = indices(image)
        ndvi, ndbi, mndwi = np.moveaxis(index, -1, 0)
        water = (valid & (mndwi > rules.water_mndwi_min) & (ndvi < rules.water_ndvi_max)
                 & (image[..., 3] < rules.water_nir_max) & (image[..., 4] < rules.water_swir1_max))
        vegetation = (valid & ~water & (ndvi > rules.vegetation_ndvi_min)
                      & (ndbi < rules.vegetation_ndbi_max) & (mndwi < rules.vegetation_mndwi_max))
        dates.append((water, vegetation))
        details.update({f"ndvi_{date}": ndvi, f"ndbi_{date}": ndbi, f"mndwi_{date}": mndwi,
                        f"water_{date}": water, f"vegetation_{date}": vegetation})
    water_both = dates[0][0] & dates[1][0] & valid
    vegetation_both = dates[0][1] & dates[1][1] & valid
    details.update(persistent_water=water_both, persistent_vegetation=vegetation_both, valid=valid)
    return water_both, vegetation_both, details


def apply_exclusion(prediction, valid, exclusion, min_pixels=MIN_PIXELS):
    """Suppress predictions, never change validity or introduce a positive pixel."""
    mask = prediction & valid & ~exclusion
    if min_pixels > 1:
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        keep = np.bincount(labels.ravel()) >= min_pixels
        keep[0] = False
        mask = keep[labels]
    return mask


def removal_counts(original, filtered, truth, valid):
    if np.any(filtered & ~original):
        raise ValueError("Exclusion introduced detections")
    removed = original & ~filtered & valid
    return {"removed_prediction_pixels": int(removed.sum()),
            "removed_true_positive_pixels": int(np.count_nonzero(removed & truth)),
            "removed_false_positive_pixels": int(np.count_nonzero(removed & ~truth))}


def comparison(city, before, after, truth, valid, water, vegetation, original, filtered, output):
    rgb = [np.clip(image[..., [2, 1, 0]] / 0.3, 0, 1) for image in (before, after)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.ravel()
    for axis, image, title in zip(axes[:3], [*rgb, truth], ["Before RGB", "After RGB", "Ground truth"]):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1); axis.set_title(title)
    classes = np.zeros((*valid.shape, 3)); classes[water] = (0, 0.45, 1); classes[vegetation] = (0, 0.85, 0.15)
    axes[3].imshow(classes); axes[3].set_title("Both dates: blue water / green vegetation")
    for axis, prediction, title in zip(axes[4:6], (original, filtered), ("Original combined mask", "After water + vegetation exclusion")):
        result = metrics(counts(prediction, truth, valid))
        axis.imshow(prediction, cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"{title}\nF1 {result['f1']:.3f} / IoU {result['iou']:.3f}")
    overlay = np.zeros((*valid.shape, 4)); overlay[filtered] = (1, 0, 0, 0.65)
    axes[6].imshow(rgb[1]); axes[6].imshow(overlay); axes[6].set_title("Filtered changes on after image")
    error = np.zeros((*valid.shape, 3))
    error[filtered & truth & valid] = (0, 0.85, 0)
    error[filtered & ~truth & valid] = (1, 0, 0)
    error[~filtered & truth & valid] = (0, 0.5, 1)
    error[~valid] = (0.6, 0.6, 0.6)
    axes[7].imshow(error); axes[7].set_title("Green TP / red FP / blue FN / gray invalid")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"OSCD / {city} / fixed persistent-surface exclusions / unchanged scoring domain")
    fig.tight_layout(); fig.savefig(output, dpi=130); plt.close(fig)


def main():
    source_report = json.loads((SOURCE / "report.json").read_text())
    split = json.loads((DATA / "development_split.json").read_text())
    if source_report["split"] != split or source_report["official_test_evaluated"]:
        raise ValueError("Source results incompatible with the frozen development protocol")
    inventory = json.loads((DATA / "locations.json").read_text())
    records = development_records(inventory, split)
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = OUT / "exclusions"; evidence.mkdir(exist_ok=True)
    rules = FilterRules()
    rows, diagnostics, inputs = [], [], {}
    for record in records:
        city = record["city"]
        before, after, truth, valid = load_pair(record)
        with np.load(ROOT / "data" / "research_outputs" / "oscd_step2" / "evidence" / f"{city}.npz") as original_evidence:
            if not np.array_equal(valid, original_evidence["valid"]):
                raise ValueError(f"Scoring domain differs from Step 2/3: {city}")
        water, vegetation, layers = persistent_masks(before, after, valid, rules)
        np.savez_compressed(evidence / f"{city}.npz", **layers)
        exclusions = {"original": np.zeros_like(valid), "water_filtered": water,
                      "water_vegetation_filtered": water | vegetation}
        diagnostics.append({"city": city, "water_pixels_both_dates": int(water.sum()),
                            "vegetation_pixels_both_dates": int(vegetation.sum()),
                            "ground_truth_change_pixels_in_water_exclusion": int(np.count_nonzero(water & truth)),
                            "ground_truth_change_pixels_in_vegetation_exclusion": int(np.count_nonzero(vegetation & truth)),
                            "valid_pixels": int(valid.sum())})
        combined = {}
        for method in METHODS:
            source = SOURCE / f"{city}_{method}.png"
            raw = np.asarray(Image.open(source))
            if raw.shape != truth.shape or not set(np.unique(raw)).issubset({0, 255}):
                raise ValueError(f"Invalid source prediction: {source}")
            inputs[str(source.relative_to(ROOT))] = sha256(source)
            original = raw == 255
            for mode, exclusion in exclusions.items():
                filtered = original if mode == "original" else apply_exclusion(original, valid, exclusion)
                row = {"city": city, "split": "validation" if city in split["validation"] else "train",
                       "method": method, "mode": mode, **metrics(counts(filtered, truth, valid)),
                       **removal_counts(original, filtered, truth, valid)}
                rows.append(row)
                Image.fromarray(filtered.astype(np.uint8) * 255).save(OUT / f"{city}_{method}_{mode}.png")
                if method == "irmad_indices_dinov3":
                    combined[mode] = filtered
        if city in ("beirut", *split["validation"]):
            comparison(city, before, after, truth, valid, water, vegetation, combined["original"],
                       combined["water_vegetation_filtered"], OUT / f"{city}_comparison.png")
        print(f"{city}: persistent water={water.sum():,}, vegetation={vegetation.sum():,}", flush=True)
    write_csv(OUT / "metrics.csv", rows)
    summary = {s: {m: {mode: aggregate([r for r in rows if r["split"] == s and r["method"] == m and r["mode"] == mode])
                       for mode in MODES} for m in METHODS} for s in ("train", "validation")}
    # Reproduce the original metrics exactly before claiming any filter effect.
    for s in summary:
        for method in METHODS:
            if summary[s][method]["original"] != source_report["results"][s][method]:
                raise ValueError(f"Original metrics differ from Step 3: {s}/{method}")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "completed",
              "split": split, "rules": asdict(rules), "rules_selected_without_label_search": True,
              "source_dino_thresholds": source_report["selected_thresholds"],
              "min_component_pixels_after_exclusion": MIN_PIXELS, "mask_dilation_pixels": 0,
              "scoring_domain": "Identical original valid pixels; exclusions produce negative predictions, not ignored pixels",
              "results": summary, "diagnostics": diagnostics,
              "source_report_sha256": sha256(SOURCE / "report.json"),
              "source_prediction_sha256": inputs, "code_sha256": sha256(Path(__file__)),
              "official_test_evaluated": False,
              "limitations": ["Index thresholds are fixed heuristics, not verified water/vegetation ground truth.",
                              "Both-date class masks preserve candidate transitions only when the heuristic classes differ.",
                              "Mixed pixels and classification errors may still suppress real urban changes; lost true positives are reported.",
                              "Four-pixel component cleanup may additionally remove fragmented detections.",
                              "No retraining or DINO threshold retuning; validation comparisons are development results."]}
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = ["# Persistent water / vegetation exclusion experiment", "",
            "Fixed heuristic masks applied to cached Step 3 predictions. Test locations were not evaluated.", "",
            "All originally valid pixels remain scored, including filtered areas. Removed true changes become false negatives.", "",
            "| Method | Filter | Mean location F1 | Pooled precision | Pooled recall | Pooled F1 |",
            "|---|---|---:|---:|---:|---:|"]
    for method in METHODS:
        for mode, result in summary["validation"][method].items():
            m = result["micro"]
            text.append(f"| {method} | {mode} | {result['macro_f1']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")
    selected_rows = [r for r in rows if r["split"] == "validation" and r["method"] == "irmad_indices_dinov3"
                     and r["mode"] == "water_vegetation_filtered"]
    removed = {key: sum(r[key] for r in selected_rows) for key in
               ("removed_prediction_pixels", "removed_true_positive_pixels", "removed_false_positive_pixels")}
    report["combined_validation_removal"] = removed
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text.extend(["", f"Combined validation mask removal: {removed['removed_false_positive_pixels']:,} false-positive pixels and {removed['removed_true_positive_pixels']:,} true-positive pixels.",
                 "", "Rules: water on both dates requires MNDWI > 0.15, NDVI < 0.15, NIR < 0.12, SWIR1 < 0.08.",
                 "Vegetation on both dates requires NDVI > 0.30, NDBI < 0, MNDWI < 0, and not water.",
                 "No dilation is applied. NDVI/NDBI/MNDWI are calculated from the original reflectances for each date.",
                 "", "These masks are index-based hypotheses and are not land-cover ground truth. Keep the unfiltered outputs for comparison.",
                 "", "[Beirut](beirut_comparison.png) / [Abu Dhabi](abudhabi_comparison.png) / [Beihai](beihai_comparison.png) / [Nantes](nantes_comparison.png).",
                 "", "Paused for user review. RemoteCLIP and QA have not been added."])
    (OUT / "RESULTS.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    for mode, result in summary["validation"]["irmad_indices_dinov3"].items():
        print(mode, "macro F1", round(result["macro_f1"], 4), "micro", result["micro"], flush=True)
    print("Combined validation removal:", removed, flush=True)


if __name__ == "__main__":
    main()
