"""Compare built-up change across the six December method stacks."""
import csv
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[3] / "data" / "garmsar" / "december_analysis"
OUT = ROOT / "change"
PRIMARY = "random forest with edges score"
SCORES = [PRIMARY, "random forest score", "fusion with edges", "fusion without edges",
          "spectral score", "radar score", "Esri annual built-up"]
SIGNALS = ["NDVI", "NDBI", "BSI", "VV dB", "VH dB", "shared edge density"]


def save(path, layers, profile):
    settings = dict(profile, count=len(layers), dtype="float32", nodata=-9999)
    with rasterio.open(path, "w", **settings) as dst:
        for i, (name, layer) in enumerate(layers.items(), 1):
            dst.set_band_description(i, name)
            dst.write(np.where(np.isfinite(layer), layer, -9999).astype("float32"), i)


def transition(first, last):
    valid = np.isfinite(first) & np.isfinite(last)
    return np.where(valid, (last >= 0.5).astype("int8") - (first >= 0.5).astype("int8"), np.nan)


def plot(path, layers, title):
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), layout="constrained")
    cmap = ListedColormap(["#3876ad", "#ece9e1", "#b8352d"])
    cmap.set_bad("#666666")
    for ax, (name, change) in zip(axes.flat, layers.items()):
        ax.imshow(change, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title + "\nRed = candidate gain   Blue = candidate loss   Gray = missing data")
    fig.savefig(path, dpi=125)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    years = range(2020, 2026)
    with (ROOT / "coverage.csv").open(newline="") as f:
        orbit = {int(row["year"]): row["sar_relative_orbit"] for row in csv.DictReader(f)}
    data = {}
    names = SCORES + SIGNALS + ["cluster ID"]
    for year in years:
        with rasterio.open(ROOT / f"{year}_methods.tif") as src:
            data[year] = {name: src.read(src.descriptions.index(name) + 1, masked=True).filled(np.nan) for name in names}
            profile = src.profile
    area = abs(profile["transform"].a * profile["transform"].e) / 1e6
    with (OUT / "change_area.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "same_radar_orbit", "method", "observed_km2", "candidate_gain_km2", "candidate_loss_km2"])
        for start, end in combinations(years, 2):
            a, b = data[start], data[end]
            changes = {name: transition(a[name], b[name]) for name in SCORES}
            layers = {f"{name} transition": change for name, change in changes.items()}
            layers.update({f"{name} difference": b[name] - a[name] for name in SCORES[:-1] + SIGNALS})
            cluster_valid = np.isfinite(a["cluster ID"]) & np.isfinite(b["cluster ID"])
            layers["cluster transition code (10 x old + new)"] = np.where(
                cluster_valid, 10 * a["cluster ID"] + b["cluster ID"], np.nan
            )
            for name, change in changes.items():
                writer.writerow([start, end, orbit[start] == orbit[end], name,
                                 round(np.isfinite(change).sum() * area, 4),
                                 round((change == 1).sum() * area, 4),
                                 round((change == -1).sum() * area, 4)])
            save(OUT / f"{start}_{end}_change.tif", layers, profile)
            if end == start + 1 or (start, end) == (2020, 2025):
                selected = [PRIMARY, "random forest score", "fusion with edges",
                            "spectral score", "radar score", "Esri annual built-up"]
                geometry = "matching radar orbit" if orbit[start] == orbit[end] else "different radar orbits"
                plot(OUT / f"{start}_{end}_comparison.png", {name: changes[name] for name in selected},
                     f"Garmsar | December {start} to {end} | {geometry}")
    # Require two successive positive observations in the same radar geometry.
    matched = [year for year in years if orbit[year] == orbit[2020]]
    scores = np.stack([data[year][PRIMARY] for year in matched])
    valid = np.isfinite(scores).all(axis=0)
    first = np.zeros(valid.shape, dtype="float32")
    for i in range(1, len(matched) - 1):
        gain = (scores[:i] < 0.5).all(axis=0) & (scores[i:] >= 0.5).all(axis=0)
        first[gain] = matched[i]
    save(OUT / "persistent_gain.tif", {"first matched-orbit year of persistent candidate gain": np.where(valid, first, np.nan)}, profile)
    print("Orbit-matched years:", matched)
    for year in matched[1:-1]:
        print(year, "persistent candidate km2:", round((first[valid] == year).sum() * area, 4))


if __name__ == "__main__":
    main()


