"""Make a compact, human-readable example for the largest region in a city."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from oscd_baseline import ROOT, DATA, load_pair
from oscd_remoteclip import crop_array, rgb_image, SUFFIX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="beirut")
    args = parser.parse_args()
    out = ROOT / "data" / "research_outputs" / "oscd_step4_refined"
    records = [r for r in json.loads((out / "regions.json").read_text()) if r["city"] == args.city]
    if not records:
        parser.error("City has no refined development regions")
    # Fixed area-based selection matches the first row of the comparison gallery.
    region = max(records, key=lambda r: (r["area_pixels"], -r["component_id"]))
    location = next(r for r in json.loads((DATA / "locations.json").read_text()) if r["city"] == args.city)
    if location["official_split"] != "train":
        raise ValueError("Official test locations are excluded")
    before, after, _, _ = load_pair(location)
    raw = np.asarray(Image.open(ROOT / "data" / "research_outputs" / "oscd_step3_filtered" / f"{args.city}_{SUFFIX}.png")) == 255
    labels, _ = ndimage.label(raw, structure=np.ones((3, 3)))
    mask = crop_array(labels == region["component_id"], region["crop"], is_mask=True)
    b, a = [rgb_image(crop_array(image, region["crop"])) for image in (before, after)]
    display = {"water": "water", "vegetation": "vegetation", "land_surface_unresolved": "land type unresolved",
               "mixed_surface_unresolved": "mixed surface; unresolved", "bare_ground": "bare ground",
               "built_up": "built-up hypothesis", "paved_surface": "paved-surface hypothesis"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for axis, image, date in zip(axes[:2], (b, a), ("before", "after")):
        label = region[f"supported_{date}"]["label"]
        support = region[f"evidence_{date}"]["water_fraction"]
        axis.imshow(image)
        axis.set_title(f"{date.capitalize()}: {display[label]}\nWater-index support: {support:.0%}", fontsize=11)
    axes[2].imshow(a)
    overlay = np.zeros((*mask.shape, 4)); overlay[mask] = (1, 0, 0, 0.6)
    axes[2].imshow(overlay); axes[2].set_title("Detected change highlighted", fontsize=11)
    for axis in axes:
        axis.axis("off")
    old = region["original_before"]["label"] + " → " + region["original_after"]["label"]
    hypothesis = region["transition_hypothesis"].replace("_", " ")
    fig.suptitle(f"{region['id']} — largest candidate region", fontsize=12)
    fig.text(0.5, 0.025, f"Old crop labels: {old}  |  New hypothesis: {hypothesis}. Verification required.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    target = out / f"{args.city}_example.png"
    fig.savefig(target, dpi=160); plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
