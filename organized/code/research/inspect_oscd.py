"""Check original OSCD pairs and create a training-location preview (no model).

Run after download_oscd.py using the OSCD environment.
"""

import argparse
import json
from pathlib import Path
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import rasterio
from rasterio.errors import NotGeoreferencedWarning

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "OSCD"
OUT = ROOT / "data" / "research_outputs" / "oscd_step1"
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def bands(directory):
    result = {}
    for path in directory.glob("*.tif"):
        match = re.search(r"(?:^|_)B(0[1-9]|1[0-2]|8A)$", path.stem, re.IGNORECASE)
        if match:
            result["B" + match.group(1).upper()] = path
    return result


def read(path):
    with rasterio.open(path) as dataset:
        return dataset.read(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="beirut", help="Preview a training location only")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    image_dirs = {p.parent.name: p.parent for p in (DATA / "raw" / "images").rglob("imgs_1_rect")}
    if len(image_dirs) != 24:
        raise ValueError(f"Expected 24 paired image locations, found {len(image_dirs)}")
    records = []
    preview = None
    images_root = next(iter(image_dirs.values())).parent
    for split, expected_count in (("train", 14), ("test", 10)):
        labels = sorted((DATA / "raw" / f"{split}_labels").rglob("*-cm.tif"))
        if len(labels) != expected_count:
            raise ValueError(f"Expected {expected_count} {split} masks, found {len(labels)}")
        official_names = set(re.split(r"[,\s]+", (images_root / f"{split}.txt").read_text().strip()))
        if {p.parent.parent.name for p in labels} != official_names:
            raise ValueError(f"Label locations do not match official {split}.txt")
        for label in labels:
            city = label.parent.parent.name
            image_dir = image_dirs[city]
            maps = [bands(image_dir / f"imgs_{date}_rect") for date in (1, 2)]
            if any(len(mapping) != 13 for mapping in maps):
                raise ValueError(f"{city}: expected 13 registered bands for each date")
            tif_mask = read(label)
            png_mask = np.asarray(Image.open(label.parent / "cm.png").convert("L"))
            values = np.unique(tif_mask).tolist()
            if not set(values).issubset({1, 2}):
                raise ValueError(f"Unexpected official TIFF encoding: {city}, values {values}")
            # Archive TIFFs use 1/2; confirmed against the binary reference PNGs.
            changed = tif_mask == 2
            png_binary = set(np.unique(png_mask)).issubset({0, 255})
            if png_binary and not np.array_equal(changed, png_mask == 255):
                raise ValueError(f"TIFF/PNG label disagreement: {city}")
            shape = changed.shape
            references = []
            for mapping in maps:
                for name, path in mapping.items():
                    with rasterio.open(path) as source:
                        if (source.height, source.width) != shape:
                            raise ValueError(f"Shape mismatch: {city} {path.name}")
                        if source.crs is not None:
                            references.append(str(source.crs))
            records.append({"city": city, "official_split": split, "shape": list(shape),
                            "bands_per_date": 13, "tif_label_values": values,
                            "tif_changed_value": 2,
                            "png_reference_check": "agrees" if png_binary else "nonbinary visualization; TIFF used",
                            "changed_pixels": int(changed.sum()),
                            "changed_percent": float(changed.mean() * 100),
                            "image_crs": sorted(set(references)),
                            "label": str(label.relative_to(ROOT)),
                            "image_directory": str(image_dir.relative_to(ROOT))})
            if city == args.city and split == "train":
                rgbs = [np.stack([read(mapping[b]) for b in ("B04", "B03", "B02")], axis=-1)
                        for mapping in maps]
                preview = (rgbs, changed)
    if len({r["city"] for r in records}) != 24:
        raise ValueError("Locations overlap across official splits")
    if preview is None:
        raise ValueError(f"Preview city must be in the training split: {args.city}")
    (OUT / "dataset_report.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (DATA / "locations.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    rgbs, changed = preview
    # One shared display stretch for both dates; raw reflectance files stay unchanged.
    stacked = np.concatenate([rgb.reshape(-1, 3) for rgb in rgbs], axis=0)
    lo, hi = np.percentile(stacked, [2, 98], axis=0)
    display = [np.clip((rgb.astype(float) - lo) / np.maximum(hi - lo, 1), 0, 1) for rgb in rgbs]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(display[0])
    axes[1].imshow(display[1])
    axes[2].imshow(changed, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[3].imshow(display[1])
    overlay = np.zeros((*changed.shape, 4))
    overlay[changed] = (1, 0, 0, 0.65)
    axes[3].imshow(overlay)
    for axis, title in zip(axes, ["Before (RGB)", "After (RGB)", "Ground truth: white = change", "Ground truth on after image"]):
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"OSCD / {args.city} / official training location / original labels, no predictions")
    fig.tight_layout()
    fig.savefig(OUT / "dataset_preview.png", dpi=150)
    plt.close(fig)
    print("PASS: 24 locations, 14 train / 10 test; 13 bands per date; mask dimensions match.")
    print(f"Binary PNG agreement: {sum(r['png_reference_check'] == 'agrees' for r in records)}/24; nonbinary visualizations are not used as labels.")
    print(f"Preview: {OUT / 'dataset_preview.png'}")
    print(f"TIFF label encodings: {sorted({tuple(r['tif_label_values']) for r in records})}")
    print(f"Locations with image CRS metadata: {sum(bool(r['image_crs']) for r in records)}/24")


if __name__ == "__main__":
    main()
