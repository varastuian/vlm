"""Step 4: RemoteCLIP context hypotheses for each filtered change region.

The detection masks are preserved exactly. Semantic context labels are not
verified building transitions and are never reported as semantic ground truth.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from oscd_baseline import ROOT, DATA, indices, load_pair
from oscd_dinov3 import development_records, sha256, write_csv

SOURCE = ROOT / "data" / "research_outputs" / "oscd_step3_filtered"
OUT = ROOT / "data" / "research_outputs" / "oscd_step4"
CHECKPOINT = ROOT / "data" / "models" / "remoteclip" / "RemoteCLIP-RN50.pt"
REVISION = "bf1d8a3ccf2ddbf7c875705e46373bfe542bce38"
SUFFIX = "irmad_indices_dinov3_water_vegetation_filtered"
MARGIN = 0.02  # Uncalibrated ambiguity flag, not an accuracy guarantee.
PROMPTS = {
    "built_up": ["A satellite image of an urban area with buildings and rooftops.",
                 "An aerial view of dense built-up land.", "A satellite image of residential or industrial buildings."],
    "vegetation": ["A satellite image of trees, forest and green vegetation.",
                   "An aerial view of a green park and woodland.", "A satellite image of natural vegetated land."],
    "water": ["A satellite image of open water, a river, lake or sea.",
              "An aerial view of a water body.", "A satellite image of coastal water."],
    "bare_ground": ["A satellite image of bare soil and exposed earth with few buildings.",
                    "An aerial view of sand and barren land.", "A satellite image of an earthworks site with exposed ground."],
    "agriculture": ["A satellite image of cultivated agricultural fields.",
                    "An aerial view of farmland and crops.", "A satellite image of cropland."],
    "paved_surface": ["A satellite image of paved roads and parking lots.",
                      "An aerial view of highways and asphalt surfaces.", "A satellite image of paved transport infrastructure."],
    "mixed_land_cover": ["A satellite image of mixed land cover with buildings, vegetation and roads.",
                         "An aerial view of a mixed urban and natural landscape.",
                         "A satellite image of a heterogeneous landscape."],
}


def extract_regions(mask):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    regions = []
    for label, slices in enumerate(ndimage.find_objects(labels), 1):
        if slices is None:
            continue
        yy, xx = np.nonzero(labels[slices] == label)
        y0, x0 = slices[0].start, slices[1].start
        regions.append({"component_id": label, "area_pixels": len(xx),
                        "bbox_xyxy": [x0, y0, slices[1].stop, slices[0].stop],
                        "centroid_xy_pixels": [float(xx.mean() + x0), float(yy.mean() + y0)]})
    if len(regions) != count or sum(r["area_pixels"] for r in regions) != int(mask.sum()):
        raise ValueError("Region extraction changed the source mask")
    return labels, regions


def crop_geometry(bbox, height, width, padding=8, min_side=32):
    x0, y0, x1, y1 = bbox
    side = max(min_side, x1 - x0 + 2 * padding, y1 - y0 + 2 * padding)
    left = int(np.floor((x0 + x1 - side) / 2)); top = int(np.floor((y0 + y1 - side) / 2))
    # Move the context square inside the image whenever it fits. This avoids
    # manufacturing long repeated strips for components near an image edge.
    if side <= width:
        left = min(max(left, 0), width - side)
    if side <= height:
        top = min(max(top, 0), height - side)
    return {"requested_xyxy": [left, top, left + side, top + side],
            "clipped_xyxy": [max(0, left), max(0, top), min(width, left + side), min(height, top + side)],
            "square_side_pixels": side}


def crop_array(image, geometry, is_mask=False):
    left, top, right, bottom = geometry["requested_xyxy"]
    x0, y0, x1, y1 = geometry["clipped_xyxy"]
    crop = image[y0:y1, x0:x1]
    padding = ((y0 - top, bottom - y1), (x0 - left, right - x1))
    if image.ndim == 3:
        padding += ((0, 0),)
    return np.pad(crop, padding, mode="constant" if is_mask else "edge")


def rgb_image(image):
    array = np.clip(image[..., [2, 1, 0]] / 0.3, 0, 1)
    return Image.fromarray(np.round(array * 255).astype(np.uint8))


def normalize(array):
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-12)


def stable_preprocess_description(preprocess):
    # torchvision Compose includes function memory addresses in its repr;
    # those are unrelated to the transform and must not invalidate caches.
    return re.sub(r" at 0x[0-9a-fA-F]+", "", str(preprocess))


def rank_classes(scores):
    if scores.ndim != 1 or scores.size != len(PROMPTS) or not np.isfinite(scores).all():
        raise ValueError("Expected finite cosine similarities for each context class")
    names = list(PROMPTS)
    order = np.argsort(-scores, kind="stable")
    return {"label": names[order[0]], "margin": float(scores[order[0]] - scores[order[1]]),
            "top_three": [{"label": names[i], "cosine_similarity": float(scores[i])} for i in order[:3]],
            "all_cosine_similarities": {name: float(score) for name, score in zip(names, scores)}}


def interpretation(before, after, delta_ndvi, delta_ndbi, context_fraction):
    ambiguous = (min(before["margin"], after["margin"]) < MARGIN or context_fraction < 0.01
                 or "mixed_land_cover" in (before["label"], after["label"]))
    if before["label"] == after["label"]:
        return "same_context_label_change_unresolved", ambiguous
    if ambiguous:
        return "context_transition_requires_review", True
    if after["label"] == "built_up" and before["label"] in ("bare_ground", "vegetation", "agriculture", "water"):
        if delta_ndbi > 0.05 or delta_ndvi < -0.10:
            return "possible_built_up_gain", False
    if before["label"] == "built_up" and after["label"] in ("bare_ground", "vegetation", "agriculture", "water"):
        if delta_ndbi < -0.05 or delta_ndvi > 0.10:
            return "possible_built_up_loss", False
    return "context_transition_unconfirmed", ambiguous


def load_remoteclip(checkpoint, device):
    import torch
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("RN50", pretrained=None)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model = model.eval().requires_grad_(False).to(device)
    return model, preprocess, open_clip.get_tokenizer("RN50")


def text_features(model, tokenizer, device):
    import torch
    result = []
    with torch.inference_mode():
        for prompts in PROMPTS.values():
            embeddings = model.encode_text(tokenizer(prompts).to(device)).float()
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
            result.append(torch.nn.functional.normalize(embeddings.mean(0), dim=0))
    return torch.stack(result).cpu().numpy()


def image_features(images, model, preprocess, device, batch_size):
    import torch
    values = []
    with torch.inference_mode():
        for offset in range(0, len(images), batch_size):
            pixels = torch.stack([preprocess(image) for image in images[offset:offset + batch_size]]).to(device)
            embedding = model.encode_image(pixels).float()
            embedding = torch.nn.functional.normalize(embedding, dim=-1)
            values.append(embedding.cpu().numpy())
    return np.concatenate(values) if values else np.empty((0, 1024), dtype=np.float32)


def gallery(city, records, before, after, labels, path):
    # Predeclared review selection: six largest regions; no reference-label selection.
    selected = sorted(records, key=lambda r: (-r["area_pixels"], r["component_id"]))[:6]
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 3, figsize=(10, 3.2 * len(selected)), squeeze=False)
    for row, region in enumerate(selected):
        geometry = region["crop"]
        b = rgb_image(crop_array(before, geometry)); a = rgb_image(crop_array(after, geometry))
        axes[row, 0].imshow(b); axes[row, 1].imshow(a); axes[row, 2].imshow(a)
        mask = crop_array(labels == region["component_id"], geometry, is_mask=True)
        overlay = np.zeros((*mask.shape, 4)); overlay[mask] = (1, 0, 0, 0.6)
        axes[row, 2].imshow(overlay)
        axes[row, 0].set_title(f"{region['id']} / before\n{region['before']['label']} (margin {region['before']['margin']:.3f})", fontsize=10)
        review = " / review" if region["ambiguous_context"] else ""
        axes[row, 1].set_title(f"After / {region['after']['label']}{review}\nmargin {region['after']['margin']:.3f}", fontsize=10)
        axes[row, 2].set_title(f"Candidate mask: {region['area_pixels']} pixels\n{region['interpretation']}", fontsize=9)
        for axis in axes[row]:
            axis.axis("off")
    fig.suptitle(f"{city}: RemoteCLIP context hypotheses / largest six regions / manual verification required", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Download the authors' RemoteCLIP RN50 checkpoint first: {args.checkpoint}")
    import torch
    import open_clip
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or install CUDA-enabled PyTorch")
    torch.set_num_threads(4); torch.manual_seed(0)
    split = json.loads((DATA / "development_split.json").read_text())
    source_report = json.loads((SOURCE / "report.json").read_text())
    if source_report["split"] != split or source_report["official_test_evaluated"]:
        raise ValueError("Source results do not match the frozen split")
    inventory = json.loads((DATA / "locations.json").read_text())
    locations = development_records(inventory, split)
    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT / "embeddings"; cache_dir.mkdir(exist_ok=True)
    checkpoint_hash = sha256(args.checkpoint)
    model, preprocess, tokenizer = load_remoteclip(args.checkpoint, args.device)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("RemoteCLIP must remain frozen")
    text = text_features(model, tokenizer, args.device)
    if text.shape != (len(PROMPTS), 1024) or not np.isfinite(text).all():
        raise ValueError("Unexpected text embedding shape or values")
    metadata = {"repo": "chendelong/RemoteCLIP", "revision": REVISION,
                "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
                "architecture": "RN50", "embedding_size": 1024, "device": args.device,
                "activation": type(model.transformer.resblocks[0].mlp.gelu).__name__,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "open_clip": open_clip.__version__, "torch": torch.__version__,
                "preprocess": stable_preprocess_description(preprocess), "rgb_reflectance_clip": [0, 0.3],
                "context_padding_pixels": 8, "minimum_context_side_pixels": 32,
                "crop_geometry": "Shift squares inside the image when possible; edge padding only when larger than raster",
                "ambiguity_margin": MARGIN, "prompts": PROMPTS,
                "score_definition": "Cosine similarity, not a calibrated probability",
                "scope": "Square context crop around candidate component, not a segmented-object classifier"}
    print(f"Loaded exact frozen RemoteCLIP RN50, {metadata['parameter_count']:,} parameters on {args.device}", flush=True)
    catalog, csv_rows, diagnostics, source_hashes = [], [], [], {}
    for location in locations:
        start = time.perf_counter(); city = location["city"]
        before, after, _, valid = load_pair(location)
        source = SOURCE / f"{city}_{SUFFIX}.png"
        raw = np.asarray(Image.open(source))
        if raw.shape != valid.shape or not set(np.unique(raw)).issubset({0, 255}):
            raise ValueError(f"Unexpected source mask: {source}")
        source_hashes[city] = sha256(source)
        mask = raw == 255
        if np.any(mask & ~valid):
            raise ValueError("Source mask contains invalid pixels")
        labels, regions = extract_regions(mask)
        if sum(r["area_pixels"] for r in regions) != int(mask.sum()):
            raise ValueError("Candidate mask changed")
        for region in regions:
            region.update(id=f"{city}:{region['component_id']:04d}", city=city,
                          split="validation" if city in split["validation"] else "train",
                          crop=crop_geometry(region["bbox_xyxy"], *valid.shape),
                          coordinates="pixel coordinates; geographic mapping not verified")
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode() + sha256(Path(__file__)).encode()
                             + before.tobytes() + after.tobytes() + mask.tobytes()).hexdigest()
        cache_path = cache_dir / f"{city}.npz"
        reused = False
        if cache_path.exists():
            with np.load(cache_path) as cache:
                if str(cache["cache_key"]) == key:
                    embeddings = cache["embeddings"].copy(); reused = True
        if not reused:
            crops = []
            for region in regions:
                for image in (before, after):
                    crops.append(rgb_image(crop_array(image, region["crop"])))
            embeddings = image_features(crops, model, preprocess, args.device, args.batch_size)
            np.savez_compressed(cache_path, embeddings=embeddings, cache_key=np.array(key))
        if embeddings.shape != (2 * len(regions), 1024) or not np.isfinite(embeddings).all():
            raise ValueError("Invalid cached or extracted image embeddings")
        similarities = embeddings @ text.T
        delta = indices(after) - indices(before)
        mean_deltas = np.stack([ndimage.mean(delta[..., k], labels, np.arange(1, len(regions) + 1))
                                for k in range(3)], axis=-1) if regions else np.empty((0, 3))
        for i, region in enumerate(regions):
            b, a = rank_classes(similarities[2 * i]), rank_classes(similarities[2 * i + 1])
            mean_delta = mean_deltas[i]
            fraction = region["area_pixels"] / region["crop"]["square_side_pixels"]**2
            hypothesis, ambiguous = interpretation(b, a, float(mean_delta[0]), float(mean_delta[1]), fraction)
            region.update(before=b, after=a, interpretation=hypothesis, ambiguous_context=ambiguous,
                          requires_human_verification=True, region_fraction_of_context=float(fraction),
                          mean_delta_ndvi=float(mean_delta[0]), mean_delta_ndbi=float(mean_delta[1]),
                          mean_delta_mndwi=float(mean_delta[2]))
            csv_rows.append({"id": region["id"], "city": city, "split": region["split"],
                             "area_pixels": region["area_pixels"], "bbox_xyxy": json.dumps(region["bbox_xyxy"]),
                             "centroid_xy_pixels": json.dumps(region["centroid_xy_pixels"]),
                             "before_context": b["label"], "before_margin": b["margin"],
                             "after_context": a["label"], "after_margin": a["margin"],
                             "interpretation": hypothesis, "ambiguous_context": ambiguous,
                             "region_fraction_of_context": fraction,
                             "mean_delta_ndvi": float(mean_delta[0]), "mean_delta_ndbi": float(mean_delta[1]),
                             "verified_before_class": "", "verified_after_class": "",
                             "verified_transition": "", "review_notes": ""})
        if city in ("beirut", *split["validation"]):
            gallery(city, regions, before, after, labels, OUT / f"{city}_semantic_review.png")
        catalog.extend(regions)
        diagnostics.append({"city": city, "regions": len(regions), "source_change_pixels": int(mask.sum()),
                            "region_pixels": sum(r["area_pixels"] for r in regions), "cache_reused": reused,
                            "seconds": time.perf_counter() - start})
        # Check masks after inference too: this stage must not overwrite detections.
        if source_hashes[city] != sha256(source):
            raise ValueError("Source mask modified during semantic annotation")
        print(f"{city}: {len(regions)} regions, {diagnostics[-1]['seconds']:.1f}s, cached={reused}", flush=True)
    (OUT / "regions.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    write_csv(OUT / "semantic_review.csv", csv_rows)
    report = {"status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
              "model": metadata, "split": split, "region_count": len(catalog),
              "interpretation_counts": dict(Counter(r["interpretation"] for r in catalog)),
              "after_context_counts": dict(Counter(r["after"]["label"] for r in catalog)),
              "ambiguous_context_count": sum(r["ambiguous_context"] for r in catalog),
              "diagnostics": diagnostics, "code_sha256": sha256(Path(__file__)),
              "source_report_sha256": sha256(SOURCE / "report.json"), "source_mask_sha256": source_hashes,
              "binary_masks_changed": False, "official_test_evaluated": False,
              "inherited_binary_validation_metrics": source_report["results"]["validation"]["irmad_indices_dinov3"]["water_vegetation_filtered"],
              "semantic_accuracy": None,
              "limitations": ["OSCD binary labels do not verify these semantic context/transition predictions.",
                              "Zero-shot context classification on high-resolution-pretrained RGB features may transfer poorly to Sentinel-2.",
                              "Crop context may dominate the small changed object; same context class does not mean no change.",
                              "Cosine similarities and margins are not calibrated probabilities.",
                              "All region labels require verification before semantic QA accuracy can be claimed.",
                              "No geographic direction, area in physical units, QA model, or SOTA result is claimed."]}
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = ["# Step 4: RemoteCLIP context hypotheses", "",
               f"Annotated all {len(catalog):,} candidate regions in 14 development locations using frozen RemoteCLIP RN50.",
               "Original filtered detection masks remain unchanged. Official test locations were not evaluated.", "",
               "Semantic accuracy is not measured: OSCD supplies binary change masks, not these context/transition labels.",
               "Cosine similarities are not probabilities. Same context label at both dates does not establish no change.", "",
               "## Interpretation counts", ""]
    summary.extend(f"- {label}: {count}" for label, count in report["interpretation_counts"].items())
    summary.extend(["", f"Ambiguous context flags: {report['ambiguous_context_count']:,}. All {len(catalog):,} labels still require verification.",
                    "", "Review the six largest candidates per city in the preview galleries, then fill verified labels in semantic_review.csv.",
                    "", "[Beirut](beirut_semantic_review.png) / [Abu Dhabi](abudhabi_semantic_review.png) / [Beihai](beihai_semantic_review.png) / [Nantes](nantes_semantic_review.png).",
                    "", "regions.json contains every candidate, its pixel geometry, per-date class rankings, spectral deltas, and review flags.",
                    "The review CSV contains all candidates; gallery selection uses area only, not reference labels.",
                    "", "Paused for user validation before question answering and geographic grounding."])
    (OUT / "RESULTS.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Completed {len(catalog)} regions. Binary masks unchanged; semantic accuracy not measured.", flush=True)


if __name__ == "__main__":
    main()
