"""Step 2: reproducible IR-MAD / spectral baselines on OSCD development data.

No official test imagery or masks are opened. Validation metrics are used for
threshold selection, so they are development results, not final test results.
"""

import argparse
import csv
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
from scipy.stats import chi2

from inspect_oscd import bands, read, ROOT, DATA

OUT = ROOT / "data" / "research_outputs" / "oscd_step2"
BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")
VALIDATION = ["abudhabi", "beihai", "nantes"]
ALPHAS = (0.0001, 0.001, 0.01, 0.1)
INDEX_THRESHOLDS = (0.0, 0.05, 0.10, 0.20)
MIN_PIXELS = 4  # Fixed 8-connected component filter, not validation-tuned.


def irmad(before, after, valid, max_iter=200, sample_size=50000, seed=0):
    """Fit weighted CCA on unlabeled pixels; return chi-square change statistic.

    The chi-square null is approximate, not a calibrated change probability.
    Per-pair unsupervised fitting is part of this detector's inference procedure.
    """
    if before.shape != after.shape or before.shape[:-1] != valid.shape:
        raise ValueError("Paired images and validity mask must have matching dimensions")
    indices = np.flatnonzero(valid)
    if indices.size < 100:
        raise ValueError("At least 100 valid pixels are needed for IR-MAD")
    rng = np.random.default_rng(seed)
    selected = rng.choice(indices, min(sample_size, indices.size), replace=False)
    n_bands = before.shape[-1]
    x = before.reshape(-1, n_bands)[selected].astype(np.float64)
    y = after.reshape(-1, n_bands)[selected].astype(np.float64)
    weights = np.ones(len(x))
    previous = np.zeros(n_bands)
    converged = False

    def whiten(covariance):
        ridge = max(float(np.trace(covariance) / n_bands) * 1e-6, 1e-12)
        values, vectors = np.linalg.eigh(covariance + ridge * np.eye(n_bands))
        return (vectors / np.sqrt(np.maximum(values, ridge))) @ vectors.T

    for iteration in range(1, max_iter + 1):
        w = weights / weights.sum()
        mx, my = w @ x, w @ y
        xc, yc = x - mx, y - my
        xx, yy = xc.T @ (w[:, None] * xc), yc.T @ (w[:, None] * yc)
        xy = xc.T @ (w[:, None] * yc)
        wx, wy = whiten(xx), whiten(yy)
        u, correlations, vt = np.linalg.svd(wx @ xy @ wy, full_matrices=False)
        a, b = wx @ u, wy @ vt.T
        # Use actual weighted MAD variances rather than assuming exact unit
        # canonical variances after regularization.
        variance = np.maximum(np.diag(a.T @ xx @ a + b.T @ yy @ b - 2 * a.T @ xy @ b), 1e-8)
        mad = xc @ a - yc @ b
        statistic = np.sum(mad * mad / variance, axis=1)
        weights = np.maximum(chi2.sf(statistic, n_bands), 1e-8)
        if np.max(np.abs(correlations - previous)) < 1e-4:
            converged = True
            break
        previous = correlations

    # Evaluate in blocks to bound temporary memory on a 16 GB laptop.
    result = np.full(valid.size, np.nan, dtype=np.float32)
    flat_x, flat_y = before.reshape(-1, n_bands), after.reshape(-1, n_bands)
    for start in range(0, indices.size, 100000):
        idx = indices[start:start + 100000]
        difference = (flat_x[idx].astype(float) - mx) @ a - (flat_y[idx].astype(float) - my) @ b
        result[idx] = np.sum(difference * difference / variance, axis=1)
    if not np.isfinite(result[valid.ravel()]).all():
        raise ValueError("Nonfinite IR-MAD statistic on valid pixels")
    return result.reshape(valid.shape), {
        "iterations": iteration, "converged": converged,
        "correlations": correlations.tolist(), "fitted_pixels": len(x), "seed": seed,
    }


def indices(image):
    _, green, red, nir, swir1, _ = np.moveaxis(image, -1, 0)
    def nd(a, b):
        return (a - b) / np.maximum(a + b, 1e-6)
    return np.stack([nd(nir, red), nd(swir1, nir), nd(green, swir1)], axis=-1)


def predict(statistic, delta, valid, alpha, index_threshold=0, min_pixels=MIN_PIXELS):
    mask = valid & (statistic > chi2.isf(alpha, len(BANDS)))
    if index_threshold > 0:
        mask &= np.max(np.abs(delta), axis=-1) >= index_threshold
    if min_pixels > 1:
        components, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        sizes = np.bincount(components.ravel())
        keep = sizes >= min_pixels
        keep[0] = False
        mask = keep[components]
    return mask


def counts(prediction, truth, valid):
    return {"tp": int(np.count_nonzero(prediction & truth & valid)),
            "fp": int(np.count_nonzero(prediction & ~truth & valid)),
            "fn": int(np.count_nonzero(~prediction & truth & valid)),
            "tn": int(np.count_nonzero(~prediction & ~truth & valid))}


def metrics(c):
    tp, fp, fn, tn = (c[k] for k in ("tp", "fp", "fn", "tn"))
    return {**c, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "iou": tp / max(tp + fp + fn, 1),
            "valid_pixels": tp + fp + fn + tn}


def aggregate(rows):
    c = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    return {"micro": metrics(c), "macro_f1": float(np.mean([r["f1"] for r in rows])),
            "macro_iou": float(np.mean([r["iou"] for r in rows]))}


def make_split(inventory):
    train = sorted(r["city"] for r in inventory if r["official_split"] == "train" and r["city"] not in VALIDATION)
    test = sorted(r["city"] for r in inventory if r["official_split"] == "test")
    split = {"train": train, "validation": VALIDATION, "test": test,
             "policy": "Fixed whole-location split before detector execution; test excluded from development."}
    if len(train) != 11 or len(test) != 10 or set(train) & set(VALIDATION):
        raise ValueError("Invalid development split")
    target = DATA / "development_split.json"
    if target.exists() and json.loads(target.read_text()) != split:
        raise ValueError("Existing development split differs; refusing to overwrite")
    target.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def load_pair(record):
    directory = ROOT / record["image_directory"]
    pair = []
    for date in (1, 2):
        mapping = bands(directory / f"imgs_{date}_rect")
        pair.append(np.stack([read(mapping[b]) for b in BANDS], axis=-1).astype(np.float32) / 10000)
    label = read(ROOT / record["label"])
    if not set(np.unique(label)).issubset({1, 2}):
        raise ValueError("Unsupported ground-truth encoding")
    valid = np.all(np.isfinite(pair[0]) & np.isfinite(pair[1]) & (pair[0] > 0) & (pair[1] > 0), axis=-1)
    return *pair, label == 2, valid


def preview(city, record, feature_path, predictions, output_path):
    before, after, truth, valid = load_pair(record)
    with np.load(feature_path) as features:
        statistic = features["irmad_statistic"].copy()
    rgb = [image[..., [2, 1, 0]] for image in (before, after)]
    combined = np.concatenate([image[valid] for image in rgb])
    lo, hi = np.percentile(combined, [2, 98], axis=0)
    rgb = [np.clip((image - lo) / np.maximum(hi - lo, 1e-6), 0, 1) for image in rgb]
    fig, ax = plt.subplots(2, 4, figsize=(16, 10))
    ax = ax.ravel()
    for axis, image, title in zip(ax[:3], [*rgb, truth], ["Before RGB", "After RGB", "Ground truth (white = change)"]):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title)
    signal = np.where(valid, np.log1p(np.maximum(statistic, 0)), np.nan)
    ax[3].imshow(signal, cmap="magma", vmax=np.nanpercentile(signal, 99))
    ax[3].set_title("IR-MAD evidence (log scale)")
    for i, (name, prediction) in enumerate(predictions.items()):
        axis = ax[4 + i]
        axis.imshow(prediction, cmap="gray", vmin=0, vmax=1)
        result = metrics(counts(prediction, truth, valid))
        axis.set_title(f"{name}: F1 {result['f1']:.3f}, IoU {result['iou']:.3f}")
    fused = predictions["IR-MAD + indices"]
    overlay = np.zeros((*truth.shape, 4))
    overlay[fused] = (1, 0.1, 0, 0.65)
    ax[6].imshow(rgb[1]); ax[6].imshow(overlay)
    ax[6].set_title("Fused prediction on after image")
    error = np.zeros((*truth.shape, 3))
    error[fused & truth & valid] = (0, 0.85, 0)
    error[fused & ~truth & valid] = (1, 0, 0)
    error[~fused & truth & valid] = (0, 0.5, 1)
    error[~valid] = (0.6, 0.6, 0.6)
    ax[7].imshow(error)
    ax[7].set_title("Green TP / red FP / blue FN / gray invalid")
    for axis in ax:
        axis.axis("off")
    fig.suptitle(f"OSCD / {city} / development results / thresholds selected on 3 validation locations")
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--sample-size", type=int, default=50000)
    args = parser.parse_args()
    if args.max_iter < 1 or args.sample_size < 100:
        parser.error("max-iter must be positive and sample-size >= 100")
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((DATA / "locations.json").read_text())
    split = make_split(inventory)
    development = [r for r in inventory if r["city"] in split["train"] + split["validation"]]
    # Fail closed before image/label IO if any official test record slipped in.
    if len(development) != 14 or any(r["official_split"] != "train" for r in development):
        raise ValueError("Only official training locations may be processed")
    feature_dir = OUT / "evidence"
    feature_dir.mkdir(exist_ok=True)
    diagnostics, validation = [], {}
    for record in development:
        city = record["city"]
        start = time.perf_counter()
        before, after, truth, valid = load_pair(record)
        statistic, info = irmad(before, after, valid, args.max_iter, args.sample_size)
        delta = indices(after) - indices(before)
        np.savez_compressed(feature_dir / f"{city}.npz", irmad_statistic=statistic,
                            delta_indices=delta.astype(np.float32), valid=valid)
        diagnostics.append({"city": city, **info, "seconds": time.perf_counter() - start,
                            "valid_fraction": float(valid.mean()),
                            "excluded_changed_pixels": int(np.count_nonzero(truth & ~valid))})
        if city in split["validation"]:
            validation[city] = (statistic, delta, truth, valid)
        print(f"{city}: {info['iterations']} iterations; converged={info['converged']}; {diagnostics[-1]['seconds']:.1f}s", flush=True)

    search, chosen = [], {}
    for method in ("irmad", "irmad_indices"):
        for alpha in ALPHAS:
            for threshold in ((0.0,) if method == "irmad" else INDEX_THRESHOLDS):
                rows = [metrics(counts(predict(statistic, delta, valid, alpha, threshold), truth, valid))
                        for statistic, delta, truth, valid in validation.values()]
                search.append({"method": method, "alpha": alpha, "index_threshold": threshold,
                               **aggregate(rows)["micro"], "macro_f1": aggregate(rows)["macro_f1"]})
        # Equal weight per location; deterministic ties prefer a stricter alpha.
        chosen[method] = max((r for r in search if r["method"] == method),
                             key=lambda r: (r["macro_f1"], -r["alpha"], r["index_threshold"]))
    with (OUT / "validation_search.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(search[0]))
        writer.writeheader(); writer.writerows(search)

    scores = []
    for record in development:
        city = record["city"]
        # Only development labels are accessed here.
        truth = read(ROOT / record["label"]) == 2
        with np.load(feature_dir / f"{city}.npz") as features:
            statistic, delta, valid = (features[k] for k in ("irmad_statistic", "delta_indices", "valid"))
        predictions = {}
        for method, params in chosen.items():
            prediction = predict(statistic, delta, valid, params["alpha"], params["index_threshold"])
            Image.fromarray(prediction.astype(np.uint8) * 255).save(OUT / f"{city}_{method}.png")
            scores.append({"city": city, "split": "validation" if city in VALIDATION else "train",
                           "method": method, **metrics(counts(prediction, truth, valid))})
            predictions["IR-MAD" if method == "irmad" else "IR-MAD + indices"] = prediction
        if city in ("beirut", "nantes"):
            preview(city, record, feature_dir / f"{city}.npz", predictions, OUT / f"{city}_comparison.png")
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]))
        writer.writeheader(); writer.writerows(scores)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "split": split,
              "parameters": {"bands": BANDS, "indices": ["NDVI", "NDBI", "MNDWI"],
                             "index_score": "max absolute before/after index difference",
                             "alpha_grid": ALPHAS, "index_threshold_grid": INDEX_THRESHOLDS,
                             "min_component_pixels": MIN_PIXELS, "connectivity": 8,
                             "max_iter": args.max_iter, "sample_size": args.sample_size, "seed": 0,
                             "radiometry": "Original OSCD L1C DN / 10000; no L2A conversion or histogram matching",
                             "validity": "All six bands finite and positive on both dates; no cloud/shadow mask",
                             "spectral_resolution": "B11/B12 native 20m, supplied resampled to the OSCD 10m grid"},
              "selection": {m: {k: r[k] for k in ("alpha", "index_threshold")} for m, r in chosen.items()},
              "results": {s: {m: aggregate([r for r in scores if r["split"] == s and r["method"] == m])
                               for m in chosen} for s in ("train", "validation")},
              "diagnostics": diagnostics, "official_test_evaluated": False,
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "limitations": ["Validation metrics select thresholds and are optimistic development results.",
                              "No semantic city-growth labels or classification are used.",
                              "No cloud/shadow QA available in this baseline; residual alignment errors remain.",
                              "Metrics exclude invalid pixels; excluded changes and coverage are recorded.",
                              "Outputs use pixel coordinates; no geographic transform is invented."]}
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for method, result in report["results"]["validation"].items():
        print(f"VALIDATION {method}: macro F1={result['macro_f1']:.4f}, micro F1={result['micro']['f1']:.4f}, micro IoU={result['micro']['iou']:.4f}")
    print(f"Results saved to {OUT}. Official test locations were not evaluated.")


if __name__ == "__main__":
    main()
