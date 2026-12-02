"""Region-focused RemoteCLIP pooling with explicit spectral consistency checks.

This is an experimental semantic annotation variant. Original detection masks
and Step 4 outputs are preserved. No semantic reference labels are invented.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from oscd_baseline import ROOT, DATA, indices, load_pair
from oscd_dinov3 import development_records, sha256, write_csv
from oscd_nuisance_filter import FilterRules
from oscd_remoteclip import (CHECKPOINT, PROMPTS, SUFFIX, crop_array, extract_regions,
                             load_remoteclip, normalize, rank_classes, rgb_image, text_features)

SOURCE = ROOT / "data" / "research_outputs" / "oscd_step4"
MASKS = ROOT / "data" / "research_outputs" / "oscd_step3_filtered"
OUT = ROOT / "data" / "research_outputs" / "oscd_step4_refined"
STRONG_FRACTION = 0.70
LOW_FRACTION = 0.20


def region_attention_pool(features, mask, pool):
    """Use pretrained Q/K/V/output projections, with mask-weighted query and keys.

    An all-one mask exactly reproduces the original attention pooling. Zero
    mask cells cannot contribute as keys/values; CNN receptive fields can still
    contain context. This is an untrained pooling intervention, not segmentation.
    """
    import torch
    import torch.nn.functional as F
    if features.ndim != 4 or mask.shape != (features.shape[0], 1, *features.shape[2:]):
        raise ValueError("Expected B,C,H,W features and B,1,H,W mask fractions")
    if not torch.isfinite(mask).all() or torch.any(mask < 0) or torch.any(mask > 1):
        raise ValueError("Mask fractions must be finite and between zero and one")
    weights = mask.flatten(2).squeeze(1)
    if torch.any(weights.sum(1) <= 0):
        raise ValueError("Region mask has no support on the feature grid")
    spatial = features.flatten(2).permute(2, 0, 1)
    query = (spatial * weights.T[..., None]).sum(0) / weights.sum(1)[:, None]
    tokens = torch.cat([query[None], spatial], dim=0)
    if tokens.shape[0] != pool.positional_embedding.shape[0]:
        raise ValueError("Feature grid does not match pretrained positional embeddings")
    tokens = tokens + pool.positional_embedding[:, None, :].to(tokens.dtype)
    key_weights = torch.cat([torch.ones_like(weights[:, :1]), weights], dim=1)
    bias = torch.where(key_weights > 0, key_weights.clamp_min(1e-12).log(), -torch.inf)
    attention_mask = bias[:, None, :].repeat_interleave(pool.num_heads, dim=0)
    output, _ = F.multi_head_attention_forward(
        query=tokens[:1], key=tokens, value=tokens,
        embed_dim_to_check=tokens.shape[-1], num_heads=pool.num_heads,
        q_proj_weight=pool.q_proj.weight, k_proj_weight=pool.k_proj.weight, v_proj_weight=pool.v_proj.weight,
        in_proj_weight=None, in_proj_bias=torch.cat([pool.q_proj.bias, pool.k_proj.bias, pool.v_proj.bias]),
        bias_k=None, bias_v=None, add_zero_attn=False, dropout_p=0,
        out_proj_weight=pool.c_proj.weight, out_proj_bias=pool.c_proj.bias,
        use_separate_proj_weight=True, training=False, need_weights=False, attn_mask=attention_mask)
    return output[0]


def focused_features(images, masks, model, preprocess, device, batch_size):
    import torch
    import torch.nn.functional as F
    focused, global_features = [], []
    if not images:
        empty = np.empty((0, model.visual.output_dim), dtype=np.float32)
        return empty, empty.copy()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.stack([preprocess(image) for image in images[start:start + batch_size]]).to(device)
            coverage = torch.cat([F.interpolate(torch.from_numpy(np.ascontiguousarray(mask)).float()[None, None],
                                                batch.shape[-2:], mode="area")
                                  for mask in masks[start:start + batch_size]], dim=0).to(device)
            visual = model.visual
            features = visual.layer4(visual.layer3(visual.layer2(visual.layer1(visual.stem(batch)))))
            coverage = F.adaptive_avg_pool2d(coverage, features.shape[-2:])
            global_features.append(F.normalize(visual.attnpool(features).float(), dim=-1).cpu().numpy())
            local = region_attention_pool(features, coverage, visual.attnpool)
            focused.append(F.normalize(local.float(), dim=-1).cpu().numpy())
    return np.concatenate(focused), np.concatenate(global_features)


def surface_fractions(image, labels, count):
    rules = FilterRules()
    ndvi, ndbi, mndwi = np.moveaxis(indices(image), -1, 0)
    water = ((mndwi > rules.water_mndwi_min) & (ndvi < rules.water_ndvi_max)
             & (image[..., 3] < rules.water_nir_max) & (image[..., 4] < rules.water_swir1_max))
    vegetation = ((ndvi > rules.vegetation_ndvi_min) & (ndbi < rules.vegetation_ndbi_max)
                  & (mndwi < rules.vegetation_mndwi_max) & ~water)
    ids = np.arange(1, count + 1)
    return [{"water_fraction": float(w), "vegetation_fraction": float(v),
             "nonwater_nonvegetated_fraction": float(1 - w - v),
             "mean_ndvi": float(nv), "mean_ndbi": float(nb), "mean_mndwi": float(mw)}
            for w, v, nv, nb, mw in zip(*(ndimage.mean(array, labels, ids)
                                        for array in (water, vegetation, ndvi, ndbi, mndwi)))]


def supported_surface(rank, evidence):
    """Separate index-supported surfaces, CLIP hypotheses, and abstention."""
    water, vegetation = evidence["water_fraction"], evidence["vegetation_fraction"]
    if water >= STRONG_FRACTION:
        return {"label": "water", "basis": "strong_region_index_support", "status": "index_hypothesis"}
    if vegetation >= STRONG_FRACTION:
        return {"label": "vegetation", "basis": "strong_region_index_support", "status": "index_hypothesis"}
    if water < LOW_FRACTION and vegetation < LOW_FRACTION:
        if rank["label"] in ("built_up", "bare_ground", "paved_surface") and rank["margin"] >= 0.02:
            return {"label": rank["label"], "basis": "focused_clip_and_no_strong_index_contradiction", "status": "clip_hypothesis"}
        return {"label": "land_surface_unresolved", "basis": "low_water_and_vegetation_support; fine_class_unresolved", "status": "unresolved"}
    return {"label": "mixed_surface_unresolved", "basis": "insufficient_dominant_surface_evidence", "status": "unresolved"}


def transition(before, after):
    land = {"land_surface_unresolved", "bare_ground", "paved_surface", "built_up"}
    b, a = before["label"], after["label"]
    if b == a:
        return "within_class_change_unresolved"
    if b == "water" and a in land:
        return "possible_water_to_land"
    if a == "water" and b in land:
        return "possible_land_to_water"
    if b == "vegetation" and a in land:
        return "possible_vegetation_to_nonvegetated_land"
    if a == "vegetation" and b in land:
        return "possible_nonvegetated_land_to_vegetation"
    if a == "built_up" and b in {"bare_ground", "paved_surface"}:
        return "possible_built_up_gain"
    if b == "built_up" and a in {"bare_ground", "paved_surface"}:
        return "possible_built_up_loss"
    return "change_type_unresolved"


def water_contradiction(label, evidence):
    return label == "water" and evidence["water_fraction"] < LOW_FRACTION


def gallery(city, regions, before, after, labels, path):
    selected = sorted(regions, key=lambda r: (-r["area_pixels"], r["component_id"]))[:6]
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 3, figsize=(11, 3.4 * len(selected)), squeeze=False)
    for row, region in enumerate(selected):
        geometry = region["crop"]
        a = rgb_image(crop_array(after, geometry))
        for col, image in enumerate((before, after)):
            date = "before" if col == 0 else "after"
            axes[row, col].imshow(rgb_image(crop_array(image, geometry)))
            old = region[f"original_{date}"]["label"]
            focused = region[f"focused_{date}"]["label"]
            result = region[f"supported_{date}"]["label"]
            evidence = region[f"evidence_{date}"]
            axes[row, col].set_title(f"{region['id']} / {date}\nold: {old} / focused: {focused}\n"
                                     f"supported: {result}\nwater {evidence['water_fraction']:.0%}, vegetation {evidence['vegetation_fraction']:.0%}", fontsize=9)
        axes[row, 2].imshow(a)
        mask = crop_array(labels == region["component_id"], geometry, is_mask=True)
        overlay = np.zeros((*mask.shape, 4)); overlay[mask] = (1, 0, 0, 0.6)
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(f"{region['area_pixels']} candidate pixels\n{region['transition_hypothesis']}\nHypothesis; verification required", fontsize=9)
        for axis in axes[row]:
            axis.axis("off")
    fig.suptitle(f"{city}: region-focused semantics + index checks / same six largest candidates", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    import torch
    torch.set_num_threads(4); torch.manual_seed(0)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")
    old_report = json.loads((SOURCE / "report.json").read_text())
    old_regions = json.loads((SOURCE / "regions.json").read_text())
    split = json.loads((DATA / "development_split.json").read_text())
    if old_report["split"] != split or old_report["official_test_evaluated"] or old_report["model"]["prompts"] != PROMPTS:
        raise ValueError("Incompatible source semantic experiment")
    if sha256(CHECKPOINT) != old_report["model"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed since Step 4")
    locations = development_records(json.loads((DATA / "locations.json").read_text()), split)
    model, preprocess, tokenizer = load_remoteclip(CHECKPOINT, args.device)
    text = text_features(model, tokenizer, args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT / "embeddings"; cache_dir.mkdir(exist_ok=True)
    config = {"pooling": "Change-mask weighted query and attention key bias using frozen RN50 projections",
              "feature_grid": [7, 7], "strong_index_fraction": STRONG_FRACTION,
              "low_index_fraction": LOW_FRACTION, "index_rules": vars(FilterRules()),
              "fine_class_margin": 0.02, "prompts": PROMPTS, "device": args.device,
              "checkpoint_sha256": sha256(CHECKPOINT), "code_sha256": sha256(Path(__file__))}
    output, rows, diagnostics = [], [], []
    for location in locations:
        start = time.perf_counter(); city = location["city"]
        before, after, _, valid = load_pair(location)
        path = MASKS / f"{city}_{SUFFIX}.png"
        if sha256(path) != old_report["source_mask_sha256"][city]:
            raise ValueError(f"Mask changed: {city}")
        mask = np.asarray(Image.open(path)) == 255
        if np.any(mask & ~valid):
            raise ValueError("Invalid source pixels")
        labels, extracted = extract_regions(mask)
        regions = [r for r in old_regions if r["city"] == city]
        if len(regions) != len(extracted) or any(r["component_id"] != e["component_id"] or r["bbox_xyxy"] != e["bbox_xyxy"]
                                               for r, e in zip(regions, extracted)):
            raise ValueError("Region IDs or geometry differ from the original experiment")
        # Verify original embeddings against their original inputs before comparisons.
        suffix = before.tobytes() + after.tobytes() + mask.tobytes()
        old_key = hashlib.sha256(json.dumps(old_report["model"], sort_keys=True).encode()
                                 + old_report["code_sha256"].encode() + suffix).hexdigest()
        with np.load(SOURCE / "embeddings" / f"{city}.npz") as original:
            if str(original["cache_key"]) != old_key:
                raise ValueError("Original context embedding cache does not match its inputs")
            old_global = original["embeddings"].copy()
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode() + suffix).hexdigest()
        cache_path = cache_dir / f"{city}.npz"
        reused = False
        if cache_path.exists():
            with np.load(cache_path) as cache:
                if str(cache["cache_key"]) == key:
                    focused = cache["focused"].copy(); new_global = cache["global_features"].copy(); reused = True
        if not reused:
            images, masks = [], []
            for region in regions:
                local_mask = crop_array(labels == region["component_id"], region["crop"], is_mask=True)
                for image in (before, after):
                    images.append(rgb_image(crop_array(image, region["crop"]))); masks.append(local_mask)
            focused, new_global = focused_features(images, masks, model, preprocess, args.device, args.batch_size)
            np.savez_compressed(cache_path, focused=focused, global_features=new_global, cache_key=np.array(key))
        if focused.shape != old_global.shape or not np.isfinite(focused).all():
            raise ValueError("Invalid focused embeddings")
        difference = float(np.max(np.abs(new_global - old_global))) if old_global.size else 0.0
        if difference > 1e-5:
            raise ValueError(f"Global encoder computation changed unexpectedly: {city}, {difference}")
        evidence_b = surface_fractions(before, labels, len(regions))
        evidence_a = surface_fractions(after, labels, len(regions))
        scores = focused @ text.T
        for i, original in enumerate(regions):
            b, a = rank_classes(scores[2 * i]), rank_classes(scores[2 * i + 1])
            eb, ea = evidence_b[i], evidence_a[i]
            sb, sa = supported_surface(b, eb), supported_surface(a, ea)
            hypothesis = transition(sb, sa)
            result = {"id": original["id"], "city": city, "split": original["split"],
                      "component_id": original["component_id"], "area_pixels": original["area_pixels"],
                      "bbox_xyxy": original["bbox_xyxy"], "centroid_xy_pixels": original["centroid_xy_pixels"],
                      "crop": original["crop"], "original_before": original["before"], "original_after": original["after"],
                      "focused_before": b, "focused_after": a, "evidence_before": eb, "evidence_after": ea,
                      "supported_before": sb, "supported_after": sa, "transition_hypothesis": hypothesis,
                      "requires_human_verification": True}
            output.append(result)
            rows.append({"id": result["id"], "city": city, "split": result["split"], "area_pixels": result["area_pixels"],
                         "old_before": original["before"]["label"], "focused_before": b["label"], "supported_before": sb["label"],
                         "old_after": original["after"]["label"], "focused_after": a["label"], "supported_after": sa["label"],
                         "water_fraction_before": eb["water_fraction"], "water_fraction_after": ea["water_fraction"],
                         "vegetation_fraction_before": eb["vegetation_fraction"], "vegetation_fraction_after": ea["vegetation_fraction"],
                         "transition_hypothesis": hypothesis, "verified_before_class": "", "verified_after_class": "",
                         "verified_transition": "", "review_notes": ""})
        if regions and city in ("beirut", *split["validation"]):
            gallery(city, output[-len(regions):], before, after, labels, OUT / f"{city}_comparison.png")
        diagnostics.append({"city": city, "regions": len(regions), "cache_reused": reused,
                            "max_global_embedding_difference": difference, "seconds": time.perf_counter() - start})
        print(f"{city}: {len(regions)} focused regions, global encoder difference {difference:.2g}, {diagnostics[-1]['seconds']:.1f}s", flush=True)
    contradictions = {"original": 0, "focused": 0, "supported": 0}
    for r in output:
        for date in ("before", "after"):
            evidence = r[f"evidence_{date}"]
            for method in contradictions:
                contradictions[method] += int(water_contradiction(r[f"{method}_{date}"]["label"], evidence))
    transitions = dict(Counter(r["transition_hypothesis"] for r in output))
    (OUT / "regions.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    write_csv(OUT / "semantic_review.csv", rows)
    report = {"status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
              "region_count": len(output), "split": split, "diagnostics": diagnostics,
              "water_index_contradictions_across_both_dates": contradictions,
              "transition_counts": transitions, "semantic_accuracy": None, "binary_masks_changed": False,
              "official_test_evaluated": False, "source_report_sha256": sha256(SOURCE / "report.json"),
              "code_sha256": sha256(Path(__file__)),
              "limitations": ["No semantic reference labels available; consistency is not semantic accuracy.",
                              "Zero supported water contradictions follow from the gating rule, not independent validation.",
                              "Experimental mask-weighted pooling was not trained; CNN receptive fields still include context.",
                              "Index thresholds are heuristic and may misclassify mixed/seasonal/shadowed pixels.",
                              "Land without water/vegetation evidence is not automatically built-up or construction.",
                              "All interpretations remain hypotheses requiring review."]}
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = ["# Improved region-focused interpretation", "",
               f"Processed {len(output):,} regions. All detection masks and source outputs are unchanged. No official test evaluation.", "",
               "## Water-label contradictions against within-region index evidence", "",
               "Counts include both dates. A contradiction means a water label with <20% water-index support.", "",
               "| Method | Contradictions |", "|---|---:|"]
    summary.extend(f"| {method} | {count} |" for method, count in contradictions.items())
    summary.extend(["", "These are index-consistency checks, not independently measured semantic accuracy.",
                    "The supported method's zero count is enforced by its rule. Do not treat it as an accuracy score.", "",
                    "## Transition hypotheses", ""])
    summary.extend(f"- {label}: {count}" for label, count in transitions.items())
    summary.extend(["", "Review the same six largest regions as the original galleries:", "",
                    "[Beirut](beirut_comparison.png) / [Abu Dhabi](abudhabi_comparison.png) / [Beihai](beihai_comparison.png) / [Nantes](nantes_comparison.png).", "",
                    "Unknown land classes are deliberately retained. Same-class changes remain unresolved.",
                    "semantic_review.csv has blank verified-label fields; semantic accuracy remains unmeasured.",
                    "Paused for user validation before QA."])
    (OUT / "RESULTS.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("Water-index contradictions:", contradictions, flush=True)
    print("Transitions:", transitions, flush=True)


if __name__ == "__main__":
    main()
