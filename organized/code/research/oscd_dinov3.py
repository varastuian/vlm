"""Step 3: frozen DINOv3 temporal features, without opening OSCD test scenes.

Download the authorized official checkpoint first, then run this script. It
never silently substitutes DINOv2 or randomly initialized weights.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from oscd_baseline import ROOT, DATA, MIN_PIXELS, aggregate, counts, load_pair, metrics, predict

MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
MODEL_DIR = ROOT / "data/models/dinov3_vitb16"
SUPPORTED = {384: ("ViT-S/16", 6, 1536), 768: ("ViT-B/16", 12, 3072)}
BASELINE = ROOT / "data" / "research_outputs" / "oscd_step2"
OUT = ROOT / "data" / "research_outputs" / "oscd_step3"
THRESHOLDS = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80)
METHODS = ("irmad_indices", "dinov3", "irmad_indices_dinov3")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_model_files(directory):
    """Check local artifacts before importing/loading any model."""
    missing = [name for name in ("config.json", "model.safetensors") if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing authorized DINOv3 files in {directory}: {', '.join(missing)}. "
            f"Accept/request access at https://huggingface.co/{MODEL_ID}, run hf auth login locally, "
            f"then hf download {MODEL_ID} config.json model.safetensors --local-dir data/models/dinov3_vitb16. "
            "No DINOv3 predictions have been produced."
        )
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    variant = SUPPORTED.get(config.get("hidden_size"))
    if (variant is None or config.get("model_type") != "dinov3_vit" or config.get("patch_size") != 16
            or config.get("num_register_tokens") != 4 or config.get("num_channels") != 3
            or config.get("num_hidden_layers") != 12 or config.get("num_attention_heads") != variant[1]
            or config.get("intermediate_size") != variant[2] or config.get("use_gated_mlp", False)):
        raise ValueError("Expected DINOv3 ViT-S/16 or ViT-B/16; refusing another architecture")
    return config


def load_backbone(directory, device):
    """Require a complete checkpoint; partial/random initialization is an error."""
    from transformers import AutoModel
    model, info = AutoModel.from_pretrained(str(directory), local_files_only=True,
                                            trust_remote_code=False, use_safetensors=True,
                                            attn_implementation="sdpa", output_loading_info=True)
    problems = {key: info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(key)}
    if problems:
        raise ValueError(f"Checkpoint did not load exactly: {problems}")
    return model.eval().requires_grad_(False).to(device)


def development_records(inventory, split):
    groups = [set(split[k]) for k in ("train", "validation", "test")]
    if [len(g) for g in groups] != [11, 3, 10] or any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Invalid or overlapping frozen split")
    selected = [r for r in inventory if r["city"] in groups[0] | groups[1]]
    if len(selected) != 14 or any(r["official_split"] != "train" for r in selected):
        raise ValueError("Official test records are not permitted in Step 3")
    if {r["city"] for r in selected} != groups[0] | groups[1]:
        raise ValueError("Missing or duplicate development locations")
    return selected


def starts(length, tile, stride):
    if length < 1 or tile < 1 or not 0 < stride <= tile:
        raise ValueError("Invalid tile geometry")
    positions = list(range(0, max(length - tile, 0) + 1, stride))
    last = max(length - tile, 0)
    if positions[-1] != last:
        positions.append(last)
    return positions


def rgb_tensor(rgb, input_size, device):
    """Fixed reflectance stretch + ImageNet normalization, shared by both dates."""
    import torch
    import torch.nn.functional as F
    image = np.clip(np.nan_to_num(rgb, nan=0, posinf=0, neginf=0) / 0.3, 0, 1)
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().unsqueeze(0).to(device)
    tensor = F.interpolate(tensor, (input_size, input_size), mode="bilinear", align_corners=False)
    mean = tensor.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = tensor.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (tensor - mean) / std


def patch_cosine(model, before, after, input_size, native_tile, device):
    import torch
    import torch.nn.functional as F
    # Keep the two date forwards separate to limit peak VRAM.
    config = model.config
    grid = input_size // config.patch_size
    features = []
    for image in (before, after):
        pixels = rgb_tensor(image, input_size, device)
        with torch.inference_mode():
            output = model(pixel_values=pixels).last_hidden_state
            tokens = output[:, 1 + config.num_register_tokens:]
            if tokens.shape[1] != grid * grid:
                raise ValueError("Unexpected number of DINOv3 patch tokens")
            features.append(F.normalize(tokens.float(), dim=-1))
    with torch.inference_mode():
        distance = (1 - (features[0] * features[1]).sum(dim=-1)).clamp(0, 2)
        distance = torch.where(distance < 1e-6, torch.zeros_like(distance), distance)
        distance = F.interpolate(distance.reshape(1, 1, grid, grid), (native_tile, native_tile),
                                 mode="bilinear", align_corners=False)
    return distance[0, 0].cpu().numpy()


def tiled_score(model, before, after, device, tile=128, stride=96, input_size=256):
    if before.shape != after.shape or before.ndim != 3 or before.shape[-1] != 3:
        raise ValueError("Expected equally shaped H x W x 3 RGB images")
    if input_size % 16 or tile < 16:
        raise ValueError("Model input must be a multiple of 16 and native tile >= 16")
    h, w = before.shape[:2]
    padding = ((0, max(tile - h, 0)), (0, max(tile - w, 0)), (0, 0))
    pair = [np.pad(image, padding, mode="edge") for image in (before, after)]
    numerator, denominator = np.zeros(pair[0].shape[:2], np.float32), np.zeros(pair[0].shape[:2], np.float32)
    window = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)), 0.05).astype(np.float32)
    tiles = 0
    for y in starts(h, tile, stride):
        for x in starts(w, tile, stride):
            crops = [image[y:y + tile, x:x + tile] for image in pair]
            distance = patch_cosine(model, *crops, input_size, tile, device)
            numerator[y:y + tile, x:x + tile] += distance * window
            denominator[y:y + tile, x:x + tile] += window
            tiles += 1
    if np.any(denominator[:h, :w] <= 0):
        raise ValueError("Tiling left uncovered pixels")
    score = (numerator / denominator)[:h, :w]
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite DINOv3 evidence")
    return score, tiles


def change_mask(method, score, valid, baseline_mask, threshold):
    if not np.isfinite(score[valid]).all():
        raise ValueError("Nonfinite score on valid pixels")
    if method == "irmad_indices":
        return baseline_mask & valid
    mask = valid & (score > threshold)
    if method == "irmad_indices_dinov3":
        mask &= baseline_mask
    elif method != "dinov3":
        raise ValueError(f"Unknown method {method}")
    components, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    keep = np.bincount(components.ravel()) >= MIN_PIXELS
    keep[0] = False
    return keep[components]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def comparison(record, score, masks, path):
    before, after, truth, valid = load_pair(record)
    rgb = [np.clip(image[..., [2, 1, 0]] / 0.3, 0, 1) for image in (before, after)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.ravel()
    for axis, image, title in zip(axes[:3], [*rgb, truth], ["Before RGB", "After RGB", "Ground truth"]):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1); axis.set_title(title)
    axes[3].imshow(np.where(valid, score, np.nan), cmap="magma", vmin=0, vmax=1)
    axes[3].set_title("Frozen DINOv3 cosine distance")
    for axis, method in zip(axes[4:7], METHODS):
        result = metrics(counts(masks[method], truth, valid))
        axis.imshow(masks[method], cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"{method}\nF1 {result['f1']:.3f}, IoU {result['iou']:.3f}")
    overlay = np.zeros((*valid.shape, 4)); overlay[masks["irmad_indices_dinov3"]] = (1, 0, 0, 0.65)
    axes[7].imshow(rgb[1]); axes[7].imshow(overlay); axes[7].set_title("Fused prediction overlay")
    for axis in axes:
        axis.axis("off")
    fig.suptitle(f"OSCD / {record['city']} / development comparison, validation-selected thresholds")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def preflight(directory):
    info = {"model_id": MODEL_ID, "model_directory": str(directory), "predictions_generated": False,
            "official_test_evaluated": False,
            "dependencies": {name: importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "safetensors")}}
    try:
        config = check_model_files(directory)
        info["weights_present"] = True
        info["architecture"] = SUPPORTED[config["hidden_size"]][0]
        info["hidden_size"] = config["hidden_size"]
    except (FileNotFoundError, ValueError) as error:
        info.update(weights_present=False, reason=str(error))
    if info["dependencies"]["torch"]:
        import torch
        info.update(torch_version=torch.__version__, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    info["status"] = "ready_to_run" if info["weights_present"] and all(info["dependencies"].values()) else "setup_incomplete"
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        info = preflight(args.model_dir)
        (OUT / "setup_status.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps(info, indent=2))
        return
    config = check_model_files(args.model_dir)
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; fix the PyTorch installation or explicitly use --device cpu")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    split = json.loads((DATA / "development_split.json").read_text())
    inventory = json.loads((DATA / "locations.json").read_text())
    records = development_records(inventory, split)
    baseline_report = json.loads((BASELINE / "report.json").read_text())
    if baseline_report["split"] != split or baseline_report["official_test_evaluated"]:
        raise ValueError("Step 2 report is incompatible with the frozen split")
    parameters = baseline_report["selection"]["irmad_indices"]
    files = {path.name: sha256(path) for path in (args.model_dir / name for name in
             ("config.json", "model.safetensors", "preprocessor_config.json")) if path.is_file()}
    model = load_backbone(args.model_dir, args.device)
    if any(p.requires_grad for p in model.parameters()) or model.training:
        raise RuntimeError("Backbone must stay frozen in evaluation mode")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    evidence = OUT / "evidence"; evidence.mkdir(exist_ok=True)
    variant = SUPPORTED[config["hidden_size"]][0]
    metadata = {"architecture": variant, "hidden_size": config["hidden_size"],
                "source": "User-supplied local Transformers checkpoint; identified by file hashes",
                "model_directory": str(args.model_dir.resolve()),
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "checkpoint_loading": "Exact: no missing, unexpected, or mismatched keys",
                "extractor_code_sha256": sha256(Path(__file__)),
                "files_sha256": files, "tile": 128, "stride": 96, "input_size": 256,
                "rgb": ["B04", "B03", "B02"], "reflectance_clip": [0, 0.3],
                "normalization_mean": [0.485, 0.456, 0.406], "normalization_std": [0.229, 0.224, 0.225],
                "feature": "L2-normalized patch tokens, 1 minus cosine similarity; CLS/register tokens excluded",
                "interpolation": "bilinear, align_corners=False; positive Hann overlap blending",
                "note": "2x interpolation adds no spatial information; nominal token spacing is 80m on the OSCD 10m grid",
                "device": args.device, "torch": torch.__version__}
    print(f"Loaded frozen {variant}: {metadata['parameter_count']:,} parameters on {args.device}", flush=True)
    # Real pretrained identical-pair check before any scored dataset inference.
    sample_record = next(r for r in records if r["city"] == "beirut")
    sample, _, _, _ = load_pair(sample_record)
    rgb = sample[:128, :128, [2, 1, 0]]
    smoke = patch_cosine(model, rgb, rgb, 256, 128, args.device)
    if float(smoke.max()) > 1e-5:
        raise ValueError("Pretrained identical-pair check failed")
    metadata["identical_pair_max_distance"] = float(smoke.max())
    print(f"Identical-pair check passed: max cosine distance {smoke.max():.2g}", flush=True)
    diagnostics, validation = [], {}
    for record in records:
        start = time.perf_counter(); city = record["city"]
        before, after, truth, valid = load_pair(record)
        cache_key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode() + before.tobytes() + after.tobytes()).hexdigest()
        target = evidence / f"{city}.npz"
        reused = False
        if target.exists():
            with np.load(target) as cache:
                if str(cache["cache_key"]) == cache_key:
                    score, tiles = cache["score"].copy(), int(cache["tiles"])
                    reused = True
        if not reused:
            score, tiles = tiled_score(model, before[..., [2, 1, 0]], after[..., [2, 1, 0]], args.device)
            np.savez_compressed(target, score=score, cache_key=np.array(cache_key), tiles=np.array(tiles))
        with np.load(BASELINE / "evidence" / f"{city}.npz") as base:
            if not np.array_equal(valid, base["valid"]):
                raise ValueError(f"Validity changed since Step 2: {city}")
            baseline_mask = predict(base["irmad_statistic"], base["delta_indices"], valid,
                                    parameters["alpha"], parameters["index_threshold"])
        if city in split["validation"]:
            validation[city] = (score, truth, valid, baseline_mask)
        diagnostics.append({"city": city, "tiles": tiles, "cached": reused, "seconds": time.perf_counter() - start})
        print(f"{city}: {tiles} tiles, {diagnostics[-1]['seconds']:.1f}s, cached={reused}", flush=True)
    search, chosen = [], {"irmad_indices": 0.0}
    for method in METHODS[1:]:
        for threshold in THRESHOLDS:
            rows = [metrics(counts(change_mask(method, score, valid, baseline_mask, threshold), truth, valid))
                    for score, truth, valid, baseline_mask in validation.values()]
            search.append({"method": method, "threshold": threshold,
                           "macro_f1": aggregate(rows)["macro_f1"], "micro_f1": aggregate(rows)["micro"]["f1"]})
        chosen[method] = max((r for r in search if r["method"] == method),
                             key=lambda r: (r["macro_f1"], r["threshold"]))["threshold"]
    write_csv(OUT / "validation_search.csv", search)
    rows = []
    for record in records:
        city = record["city"]
        _, _, truth, valid = load_pair(record)
        with np.load(evidence / f"{city}.npz") as cache:
            score = cache["score"].copy()
        with np.load(BASELINE / "evidence" / f"{city}.npz") as base:
            baseline_mask = predict(base["irmad_statistic"], base["delta_indices"], valid,
                                    parameters["alpha"], parameters["index_threshold"])
        masks = {}
        for method in METHODS:
            masks[method] = change_mask(method, score, valid, baseline_mask, chosen[method])
            Image.fromarray(masks[method].astype(np.uint8) * 255).save(OUT / f"{city}_{method}.png")
            rows.append({"city": city, "split": "validation" if city in split["validation"] else "train",
                         "method": method, **metrics(counts(masks[method], truth, valid))})
        if city in ("beirut", "nantes"):
            comparison(record, score, masks, OUT / f"{city}_comparison.png")
    write_csv(OUT / "metrics.csv", rows)
    results = {s: {m: aggregate([r for r in rows if r["split"] == s and r["method"] == m]) for m in METHODS}
               for s in ("train", "validation")}
    for s in results:
        if not np.isclose(results[s]["irmad_indices"]["macro_f1"], baseline_report["results"][s]["irmad_indices"]["macro_f1"]):
            raise ValueError("Reproduced baseline differs from Step 2")
    report = {"status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
              "model": metadata, "backbone_frozen": True, "split": split,
              "baseline_report_sha256": sha256(BASELINE / "report.json"),
              "code_sha256": sha256(Path(__file__)), "threshold_grid": THRESHOLDS,
              "selected_thresholds": chosen, "results": results, "diagnostics": diagnostics,
              "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if args.device == "cuda" else None,
              "official_test_evaluated": False,
              "limitations": ["Validation thresholds are tuned; these are not final test results.",
                              "This local RGB DINOv3 checkpoint has not been trained here for Sentinel-2 change detection.",
                              "Patch embeddings and interpolation cannot recover subpixel building boundaries.",
                              "No semantic growth labels, geographic QA, RemoteCLIP, or language model used.",
                              "Frozen cosine differences can respond to nuisance changes; improvement is not guaranteed."]}
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = ["# Step 3: measured development comparison", "", "Validation thresholds are tuned; official test locations were not evaluated.", "",
               "| Method | Mean location F1 | Pooled F1 | Pooled IoU |", "|---|---:|---:|---:|"]
    for method, result in results["validation"].items():
        summary.append(f"| {method} | {result['macro_f1']:.4f} | {result['micro']['f1']:.4f} | {result['micro']['iou']:.4f} |")
        print(method, result["macro_f1"], flush=True)
    summary.extend(["", "Review Beirut/Nantes comparison images. Backbone weights were frozen; no SOTA or semantic city-growth claim is made.",
                    "", "Paused for user validation before adding RemoteCLIP."])
    (OUT / "RESULTS.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
