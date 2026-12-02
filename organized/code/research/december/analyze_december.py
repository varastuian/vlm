"""Compare built-up detection methods on the six Garmsar December image pairs."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests
from rasterio.io import MemoryFile
from rasterio.transform import array_bounds
from rasterio.vrt import WarpedVRT
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[3] / "data" / "garmsar"
DATA = ROOT / "monthly"
OUT = ROOT / "december_analysis"
YEARS = range(2020, 2026)
WORLD_COVER = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_N33E051_Map.tif"
)
ESRI_EXPORT = (
    "https://ic.imagery1.arcgis.com/arcgis/rest/services/"
    "Sentinel2_10m_LandCover/ImageServer/exportImage"
)
S2_ITEMS = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items"


def scale(values, low, high):
    return np.clip((values - low) / (high - low), 0, 1)


def index(a, b):
    return (a - b) / np.maximum(a + b, 1e-6)


def edges(values, valid):
    """Smooth by valid-data weight, then exclude gradients near missing data."""
    weight = ndi.gaussian_filter(valid.astype("float32"), 1)
    smoothed = ndi.gaussian_filter(np.where(valid, values, 0), 1) / np.maximum(weight, 1e-6)
    magnitude = np.hypot(*np.gradient(smoothed))
    return np.where(ndi.binary_erosion(valid, iterations=4), magnitude, np.nan)


def load(year, rows):
    optical, sar = (rows[(f"{year}_12", sensor)] for sensor in ("Sentinel-2", "Sentinel-1 SAR"))
    def open_scene(row, suffix):
        fallback = OUT / f"{year}_12_{suffix}_coverage.tif"
        return rasterio.open(fallback if fallback.is_file() else DATA / row["file"])

    with open_scene(optical, "S2") as src:
        profile = src.profile
        tags = src.tags()
        if Path(src.name).parent == OUT:
            optical = dict(optical, scene_id=tags["scene_id"], acquired_utc=tags["acquisition"])
        optical_bands = src.read([2, 3, 4, 8, 11]).astype("float32")
        scl = src.read(13)
    with open_scene(sar, "S1") as src:
        if Path(src.name).parent == OUT:
            tags = src.tags()
            sar = dict(sar, scene_id=tags["scene_id"], acquired_utc=tags["acquisition"],
                       orbit_state=tags["orbit_state"], relative_orbit=tags["relative_orbit"])
        if (src.crs, src.transform, src.shape) != (
            profile["crs"], profile["transform"], (profile["height"], profile["width"])
        ):
            raise ValueError(f"{year}: Sentinel grids differ")
        vv, vh = src.read()
    opt_ok = np.isin(scl, [4, 5, 6, 7]) & np.all(optical_bands > 0, axis=0)
    baseline = tags.get("processing_baseline")
    if not baseline:
        response = requests.get(f"{S2_ITEMS}/{optical['scene_id']}", timeout=45)
        response.raise_for_status()
        baseline = response.json()["properties"]["s2:processing_baseline"]
    offset = 1000 if float(baseline) >= 4 else 0
    blue, green, red, nir, swir = np.maximum(optical_bands - offset, 0)
    sar_ok = (vv > 0) & (vh > 0)
    vv = 10 * np.log10(np.where(sar_ok, vv, 1))
    vh = 10 * np.log10(np.where(sar_ok, vh, 1))
    ndvi, ndbi = index(nir, red), index(swir, nir)
    bsi = index(swir + red, nir + blue)
    # Use normalized optical indices for edges to reduce brightness sensitivity.
    optical_edge = edges(index(green, swir), opt_ok)
    radar_edge = edges(vv, sar_ok)
    supported = np.isfinite(optical_edge) & np.isfinite(radar_edge)
    # Dilate by one pixel to tolerate small differences in apparent edge location.
    optical_hit = optical_edge > 0.025
    radar_hit = radar_edge > 0.75
    agreement = (
        (optical_hit & ndi.maximum_filter(radar_hit, size=3))
        | (radar_hit & ndi.maximum_filter(optical_hit, size=3))
    )
    count = ndi.uniform_filter(supported.astype("float32"), size=9)
    density = ndi.uniform_filter((agreement & supported).astype("float32"), size=9) / np.maximum(count, 1e-6)
    basic = np.stack([ndvi, ndbi, bsi, scale(vv, -22, 0), scale(vh, -30, -5)], axis=-1)
    # Fixed weights and ranges across years. These are heuristic scores, not probabilities.
    low_vegetation = 1 - scale(ndvi, 0.1, 0.5)
    spectral = scale(ndbi, -0.15, 0.35) * low_vegetation
    radar = (basic[..., 3] + basic[..., 4]) / 2
    fusion = (spectral + radar) / 2
    fusion_edge = 0.75 * fusion + 0.25 * scale(density, 0, 0.35)
    return dict(
        profile=profile, optical=optical, sar=sar, opt_ok=opt_ok, sar_ok=sar_ok,
        valid=supported & (count >= 0.8), basic=basic, density=density,
        rgb=scale(np.stack([red, green, blue], axis=-1), 300, 4200),
        swir=scale(np.stack([swir, nir, red], axis=-1), 300, 5500),
        ndbi=ndbi, ndvi=ndvi, bsi=bsi, spectral=spectral, vv=vv, vh=vh,
        radar=radar, fusion=fusion, fusion_edge=fusion_edge,
    )


def reference(profile):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="30"):
        with rasterio.open(WORLD_COVER) as src:
            with WarpedVRT(src, **{k: profile[k] for k in ("crs", "transform", "width", "height")}) as vrt:
                return vrt.read(1)


def annual_built_up(year, profile):
    """Fetch published deep-learning labels on the same grid as the imagery."""
    width, height = profile["width"], profile["height"]
    bounds = array_bounds(height, width, profile["transform"])
    epsg = profile["crs"].to_epsg()
    response = requests.get(ESRI_EXPORT, params={
        "bbox": ",".join(map(str, bounds)),
        "bboxSR": epsg, "imageSR": epsg, "size": f"{width},{height}",
        "format": "tiff", "f": "image", "interpolation": "RSP_NearestNeighbor",
        "mosaicRule": json.dumps({"mosaicMethod": "esriMosaicAttribute", "where": f"Year = {year}"}),
        "renderingRule": json.dumps({"rasterFunction": "None"}),
    }, timeout=90)
    response.raise_for_status()
    with MemoryFile(response.content) as mem, mem.open() as src:
        if src.count != 1 or src.crs != profile["crs"] or not src.transform.almost_equals(profile["transform"]):
            raise ValueError(f"Unexpected Esri reference grid for {year}")
        classes = src.read(1)
    if classes.shape != (height, width) or not np.isin(classes, [0, 1, 2, 4, 5, 7, 8, 9, 10, 11]).all():
        raise ValueError(f"Unexpected Esri reference classes for {year}")
    return np.where(np.isin(classes, [0, 10]), np.nan, classes == 7)


def predict(model, features, valid, *, probability=False):
    result = np.full(valid.shape, np.nan, dtype="float32")
    points = features[valid]
    chunks = np.array_split(points, max(1, (len(points) + 99999) // 100000))
    if len(points):
        result[valid] = np.concatenate([
            model.predict_proba(chunk)[:, 1] if probability else model.predict(chunk)
            for chunk in chunks
        ])
    return result


def compare_reference(ref, holdout, predictions):
    truth = ref[holdout] == 50
    metrics = []
    for label, predicted in predictions.items():
        scores = predicted[holdout]
        pred = scores >= 0.5
        tp = int(np.count_nonzero(pred & truth))
        fp = int(np.count_nonzero(pred & ~truth))
        fn = int(np.count_nonzero(~pred & truth))
        metrics.append((label, tp, fp, fn, tp / max(tp + fp + fn, 1), average_precision_score(truth, scores)))
    with (OUT / "worldcover_agreement.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "true_positive", "false_positive", "false_negative", "iou_at_0.5", "average_precision"])
        writer.writerows(metrics)


def write_map(year, data, maps):
    profile = data["profile"].copy()
    profile.update(count=len(maps), dtype="float32", nodata=-9999)
    with rasterio.open(OUT / f"{year}_methods.tif", "w", **profile) as dst:
        for band, (label, values) in enumerate(maps.items(), 1):
            dst.write(np.where(np.isfinite(values), values, -9999).astype("float32"), band)
            dst.set_band_description(band, label)
        dst.update_tags(optical_scene=data["optical"]["scene_id"], radar_scene=data["sar"]["scene_id"])
        dst.update_tags(
            annual_reference="Esri and Impact Observatory, Sentinel-2 10m Land Use/Land Cover Time Series",
            worldcover_reference="ESA WorldCover 2021 v200, CC BY 4.0",
        )


def panel(year, data, layers):
    fig, axes = plt.subplots(4, 4, figsize=(14, 14), layout="constrained")
    sar = data["sar"]
    optical_date = data["optical"]["acquired_utc"][:10]
    fig.suptitle(
        f"Garmsar | December {year}\nSentinel-2 {optical_date} | "
        f"Sentinel-1 {sar['acquired_utc'][:10]} ({sar['orbit_state']}, orbit {sar['relative_orbit']})"
    )
    for ax, (title, array, style) in zip(axes.flat, layers):
        ax.imshow(array, interpolation="nearest", **style)
        ax.set_title(title, fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(OUT / f"{year}_comparison.png", dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    with (DATA / "manifest.csv").open(newline="") as f:
        rows = {(row["period"], row["sensor"]): row for row in csv.DictReader(f)}
    rng = np.random.default_rng(19)
    with ThreadPoolExecutor(max_workers=6) as executor:
        data = dict(zip(YEARS, executor.map(lambda year: load(year, rows), YEARS)))
        references = dict(zip(YEARS, executor.map(annual_built_up, YEARS, (d["profile"] for d in data.values()))))
    sample = []
    for d in data.values():
        points = d["basic"][d["valid"]]
        sample.append(points[rng.choice(len(points), min(12000, len(points)), replace=False)])
    cluster = KMeans(n_clusters=6, random_state=19, n_init=10).fit(np.concatenate(sample))
    ref = reference(data[2021]["profile"])
    d = data[2021]
    # Split by contiguous west/east regions, with a 200 m gap.
    cols = np.indices(ref.shape)[1]
    cut = int(ref.shape[1] * 0.6)
    train = d["valid"] & (ref != 0) & (cols < cut - 10)
    holdout = d["valid"] & (ref != 0) & (cols >= cut + 10)
    labels = ref[train] == 50
    indices = rng.choice(len(labels), min(60000, len(labels)), replace=False)
    if len(np.unique(labels[indices])) != 2 or len(np.unique(ref[holdout] == 50)) != 2:
        raise ValueError("Both built-up and other land are required in the 2021 train and holdout regions")
    models = []
    for include_edge in [False, True]:
        features = np.dstack([d["basic"], d["density"]]) if include_edge else d["basic"]
        model = RandomForestClassifier(
            n_estimators=100, max_depth=14, min_samples_leaf=8,
            class_weight="balanced", n_jobs=4, random_state=19,
        )
        models.append(model.fit(features[train][indices], labels[indices]))
    def mask(values, valid):
        return np.where(valid, values, np.nan)

    # Compare annual changes only against an earlier scene with the same radar geometry.
    previous = {}
    coverage_rows = []
    for year, d in data.items():
        o, s, valid = d["opt_ok"], d["sar_ok"], d["valid"]
        coverage_rows.append((year, d["optical"]["acquired_utc"], d["sar"]["acquired_utc"],
                              d["sar"]["relative_orbit"], o.mean(), s.mean(), valid.mean()))
        basic = d["basic"]
        clusters = predict(cluster, basic, valid)
        rf = predict(models[0], basic, valid, probability=True)
        rf_edges = predict(models[1], np.dstack([basic, d["density"]]), valid, probability=True)
        orbit = (d["sar"]["orbit_state"], d["sar"]["relative_orbit"])
        change = np.full(valid.shape, np.nan, dtype="float32")
        change_label = "No earlier matching radar orbit"
        if orbit in previous:
            prior_year, prior = previous[orbit]
            change = mask(d["fusion_edge"] - prior["fusion_edge"], valid & prior["valid"])
            change_label = f"Fusion score change vs {prior_year}"
        previous[orbit] = (year, d)
        optical_change = np.full(valid.shape, np.nan, dtype="float32")
        if year - 1 in data:
            prior_optical = data[year - 1]
            optical_change = mask(d["spectral"] - prior_optical["spectral"], o & prior_optical["opt_ok"])
        matched_orbit = np.isfinite(change).any()
        if not matched_orbit:
            change_label = f"Optical score change vs {year - 1}" if year - 1 in data else "First December"
        maps = {
            "NDVI": mask(d["ndvi"], o), "NDBI": mask(d["ndbi"], o), "BSI": mask(d["bsi"], o),
            "VV dB": mask(d["vv"], s), "VH dB": mask(d["vh"], s),
            "spectral score": mask(d["spectral"], o), "radar score": mask(d["radar"], s),
            "shared edge density": mask(d["density"], valid), "cluster ID": clusters,
            "fusion without edges": mask(d["fusion"], valid),
            "fusion with edges": mask(d["fusion_edge"], valid),
            "random forest score": rf, "random forest with edges score": rf_edges,
            "matched orbit change": change,
            "optical score change vs prior December": optical_change,
            "Esri annual built-up": references[year],
        }
        write_map(year, d, maps)
        unit = dict(cmap="magma", vmin=0, vmax=1)
        index_style = dict(cmap="RdBu_r", vmin=-0.6, vmax=0.6)
        panel(year, d, [
            ("RGB", np.where(o[..., None], d["rgb"], 0), {}),
            ("SWIR / NIR / red", np.where(o[..., None], d["swir"], 0), {}),
            ("NDVI", maps["NDVI"], index_style), ("NDBI", maps["NDBI"], index_style),
            ("Bare Soil Index", maps["BSI"], index_style),
            ("VV backscatter (dB)", maps["VV dB"], dict(cmap="gray", vmin=-22, vmax=0)),
            ("VH backscatter (dB)", maps["VH dB"], dict(cmap="gray", vmin=-30, vmax=-5)),
            ("Shared edge density", maps["shared edge density"], dict(cmap="magma", vmin=0, vmax=0.35)),
            ("K-means clusters", clusters, dict(cmap="tab10", vmin=0, vmax=9)),
            ("Fusion without edges", maps["fusion without edges"], unit),
            ("Fusion with edges", maps["fusion with edges"], unit),
            ("Random Forest", rf, unit), ("Random Forest with edges", rf_edges, unit),
            ("ESA WorldCover 2021 reference", np.where(ref != 0, ref == 50, np.nan), unit),
            (change_label, change if matched_orbit else optical_change,
             dict(cmap="RdBu_r", vmin=-0.35, vmax=0.35)),
            ("Esri annual built-up (deep learning)", references[year], unit),
        ])
        if year == 2021:
            compare_reference(ref, holdout, {
                "spectral": maps["spectral score"], "radar": maps["radar score"],
                "fusion": maps["fusion without edges"], "fusion with edges": maps["fusion with edges"],
                "random forest": rf, "random forest with edges": rf_edges,
            })
        print(year, d["sar"]["orbit_state"], f"{valid.mean():.1%} valid", flush=True)
    with (OUT / "coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "optical_acquired", "sar_acquired", "sar_relative_orbit",
                         "optical_valid_fraction", "radar_valid_fraction", "fusion_valid_fraction"])
        writer.writerows(coverage_rows)


if __name__ == "__main__":
    main()

