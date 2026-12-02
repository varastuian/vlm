"""Garmsar: Sentinel-2 and Sentinel-1 RTC single-scene products."""
from __future__ import annotations

import calendar
import csv
import json
import math
import re
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from filelock import FileLock
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
CENTER = (52.34085, 35.21824)  # (longitude, latitude): Garmsar, Iran
CRS = "EPSG:32639"  # UTM 39N
S2_BANDS = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B11", "B12", "SCL",
]
S1_BANDS = ["vv", "vh"]
MANIFEST_FIELDS = [
    "period", "sensor", "window_start", "window_end", "status", "acquired_utc",
    "scene_id", "cloud_percent_scene", "orbit_state", "relative_orbit",
    "file", "error",
]
SENSORS = {
    "Sentinel-2": ("sentinel-2-l2a", S2_BANDS, "S2"),
    "Sentinel-1 SAR": ("sentinel-1-rtc", S1_BANDS, "S1_VV_VH"),
}
CADENCES = {"monthly": "Monthly", "quarterly": "Quarterly", "yearly": "Yearly (June–September)"}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "garmsar" / "monthly"


def bbox_around_garmsar(radius_km: int) -> tuple[float, float, float, float]:
    longitude, latitude = CENTER
    lat_deg = radius_km / 111.32
    lon_deg = radius_km / (111.32 * math.cos(math.radians(latitude)))
    return (longitude - lon_deg, latitude - lat_deg, longitude + lon_deg, latitude + lat_deg)


def common_grid(bbox, resolution_m: int) -> dict:
    west, south, east, north = transform_bounds("EPSG:4326", CRS, *bbox, densify_pts=21)
    west = math.floor(west / resolution_m) * resolution_m
    north = math.ceil(north / resolution_m) * resolution_m
    width = math.ceil((east - west) / resolution_m)
    height = math.ceil((north - south) / resolution_m)
    return {
        "transform": from_origin(west, north, resolution_m, resolution_m),
        "width": width,
        "height": height,
    }


def acquisition_windows(start_year: int, end_year: int, cadence: str):
    """Return (period_slug, start_date, end_date), one chosen acquisition per period."""
    for year in range(start_year, end_year + 1):
        if cadence == "yearly":
            yield f"{year}", date(year, 6, 1), date(year, 9, 30)
        elif cadence == "quarterly":
            for quarter in range(4):
                month_start = 1 + quarter * 3
                month_end = month_start + 2
                last_day = calendar.monthrange(year, month_end)[1]
                yield (
                    f"{year}_Q{quarter + 1}",
                    date(year, month_start, 1),
                    date(year, month_end, last_day),
                )
        else:  # Monthly
            for month in range(1, 13):
                last_day = calendar.monthrange(year, month)[1]
                yield f"{year}_{month:02d}", date(year, month, 1), date(year, month, last_day)


def find_best_scene(catalog, collection, bbox, first, last, cloud_limit, orbit_choice, reference=None):
    period = f"{first.isoformat()}T00:00:00Z/{last.isoformat()}T23:59:59Z"
    matches = catalog.search(collections=[collection], bbox=bbox, datetime=period, max_items=500)
    if collection == "sentinel-2-l2a":
        candidates = (
            item for item in matches.items()
            if all(band in item.assets for band in S2_BANDS)
            and item.properties.get("eo:cloud_cover") is not None
            and float(item.properties["eo:cloud_cover"]) <= cloud_limit
        )
        return min(
            candidates,
            key=lambda item: (float(item.properties["eo:cloud_cover"]), item.datetime),
            default=None,
        )

    candidates = (
        item for item in matches.items()
        if all(band in item.assets for band in S1_BANDS)
        and (orbit_choice == "Any" or item.properties.get("sat:orbit_state", "").lower() == orbit_choice.lower())
    )
    if reference is None:
        reference = datetime.combine(first, datetime.min.time(), tzinfo=timezone.utc)
        reference += (datetime.combine(last, datetime.min.time(), tzinfo=timezone.utc) - reference) / 2
    return min(
        candidates,
        key=lambda item: abs((item.datetime - reference).total_seconds()),
        default=None,
    )


def export_scene(item, bands, target: Path, grid: dict, is_sar=False):
    dtype = "float32" if is_sar else "uint16"
    nodata = -9999.0 if is_sar else 0
    # A temporary file prevents a failed scene from looking successfully downloaded.
    temp = target.with_suffix(".partial.tif")
    try:
        profile = {
            "driver": "GTiff", "width": grid["width"], "height": grid["height"],
            "count": len(bands), "dtype": dtype, "crs": CRS,
            "transform": grid["transform"], "nodata": nodata,
            "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
        }
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3",
                          GDAL_HTTP_CONNECTTIMEOUT="15", GDAL_HTTP_TIMEOUT="60"):
            with rasterio.open(temp, "w", **profile) as output:
                for idx, band in enumerate(bands, start=1):
                    with rasterio.open(item.assets[band].href) as source:
                        array = np.full((grid["height"], grid["width"]), nodata, dtype=dtype)
                        reproject(
                            source=rasterio.band(source, 1), destination=array,
                            src_transform=source.transform, src_crs=source.crs,
                            src_nodata=source.nodata, dst_transform=grid["transform"],
                            dst_crs=CRS, dst_nodata=nodata,
                            resampling=Resampling.nearest if band == "SCL" else Resampling.bilinear,
                        )
                        output.write(array, idx)
                        output.set_band_description(idx, band.upper())
                output.update_tags(**raster_tags(item))
        temp.replace(target)
    finally:
        if temp.exists():
            temp.unlink()


def raster_tags(item):
    tags = {"scene_id": item.id, "acquisition": item.datetime.isoformat()}
    for tag, prop in (("cloud_percent_scene", "eo:cloud_cover"),
                      ("orbit_state", "sat:orbit_state"),
                      ("relative_orbit", "sat:relative_orbit")):
        if item.properties.get(prop) is not None:
            tags[tag] = str(item.properties[prop])
    return tags


def configuration(start_year, end_year, cadence, bbox, resolution, cloud_limit, orbit, sensors):
    return {
        "location": "Garmsar, Semnan Province, Iran",
        "center_lonlat": list(CENTER), "bbox_lonlat": list(bbox), "crs": CRS,
        "resolution_m": resolution, "start_year": start_year, "end_year": end_year,
        "cadence": CADENCES[cadence], "s2_max_cloud_percent_scene": cloud_limit,
        "sar_orbit": orbit, "sensors": list(sensors),
        "bands_s2": S2_BANDS, "bands_s1": S1_BANDS,
        "note": (
            "One acquisition per period, not a cloud-free composite. "
            "S2 band values are stored as provided by the source; harmonize reflectance "
            "across processing baselines before training. SCL is NOT applied to mask clouds. "
            "S1 RTC values are linear backscatter; no dB conversion. "
            "20 m and 60 m bands are resampled when a 10 m output grid is requested."
        ),
    }


def read_manifest(path):
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        return {(row["period"], row["sensor"]): row for row in csv.DictReader(stream)}


def write_manifest(path, records, keys):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records[key] for key in keys if key in records)
    temporary.replace(path)


def cached_scene(path, grid, bands, previous, row):
    with rasterio.open(path) as raster:
        if (
            raster.crs != CRS or raster.width != grid["width"] or raster.height != grid["height"]
            or not raster.transform.almost_equals(grid["transform"])
            or raster.descriptions != tuple(band.upper() for band in bands)
        ):
            raise ValueError(f"Existing TIFF has unexpected grid or bands: {path.name}")
        tags = raster.tags()
    scene_id, acquisition = tags.get("scene_id"), tags.get("acquisition")
    if not scene_id or not acquisition:
        raise ValueError(f"Existing TIFF lacks scene provenance: {path.name}")
    datetime.fromisoformat(acquisition)
    if previous and previous.get("scene_id") and (
        previous["scene_id"] != scene_id or previous["acquired_utc"] != acquisition
    ):
        raise ValueError(f"Existing TIFF and manifest disagree: {path.name}")
    row.update(status="already_exists", scene_id=scene_id, acquired_utc=acquisition)
    for name in ("cloud_percent_scene", "orbit_state", "relative_orbit"):
        row[name] = tags.get(name, (previous or {}).get(name, ""))


def open_catalog():
    from pystac_client import Client
    from pystac_client.stac_api_io import StacApiIO

    return Client.open(STAC_URL, stac_io=StacApiIO(timeout=30, max_retries=3))


def sign_scene(item):
    import planetary_computer

    return planetary_computer.sign(item)


def recorded_scene(catalog, collection, scene_id):
    items = catalog.search(collections=[collection], ids=[scene_id], max_items=1)
    item = next(items.items(), None)
    if item is None:
        raise ValueError(f"Recorded scene is no longer available: {scene_id}")
    return item


def download_time_series(start_year, end_year, cadence, radius, resolution, cloud_limit, orbit,
                         sensors, folder, on_progress=None):
    bbox = bbox_around_garmsar(radius)
    grid = common_grid(bbox, resolution)
    windows = list(acquisition_windows(start_year, end_year, cadence))
    config = configuration(start_year, end_year, cadence, bbox, resolution, cloud_limit, orbit, sensors)
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / "configuration.json"
    manifest_path = folder / "manifest.csv"
    keys = [(period, sensor) for period, _, _ in windows for sensor in sensors]
    catalog = None
    with FileLock(folder / ".download.lock", timeout=0):
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("Output folder contains different settings. Choose another output folder.")
        else:
            if manifest_path.exists() or any(folder.rglob("*.tif")):
                raise ValueError("Output folder has existing data without a configuration. Choose another folder.")
            temporary = config_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
            temporary.replace(config_path)
        records = read_manifest(manifest_path)
        completed = []
        for step, (period, first, last) in enumerate(windows, start=1):
            year_dir = folder / period[:4]
            year_dir.mkdir(exist_ok=True)
            optical_date = None
            for sensor in sensors:
                key = (period, sensor)
                collection, bands, suffix = SENSORS[sensor]
                path = year_dir / f"{period}_{suffix}.tif"
                row = dict.fromkeys(MANIFEST_FIELDS, "")
                row.update(period=period, sensor=sensor, window_start=str(first), window_end=str(last))
                previous = records.get(key)
                try:
                    if path.exists():
                        cached_scene(path, grid, bands, previous, row)
                        row["file"] = path.relative_to(folder).as_posix()
                    else:
                        if catalog is None:
                            catalog = open_catalog()
                        if previous and previous.get("scene_id"):
                            item = recorded_scene(catalog, collection, previous["scene_id"])
                        else:
                            item = find_best_scene(catalog, collection, bbox, first, last, cloud_limit, orbit,
                                                   reference=optical_date)
                        if item is None:
                            row["status"] = "no_scene"
                        else:
                            export_scene(sign_scene(item), bands, path, grid, is_sar=sensor == "Sentinel-1 SAR")
                            tags = raster_tags(item)
                            row.update({key: value for key, value in tags.items() if key in row})
                            row.update(status="downloaded", acquired_utc=tags["acquisition"],
                                       file=path.relative_to(folder).as_posix())
                    if sensor == "Sentinel-2" and row["acquired_utc"]:
                        optical_date = datetime.fromisoformat(row["acquired_utc"])
                except Exception as exc:
                    if previous and previous.get("scene_id"):
                        row.update(previous)
                    message = re.sub(r"https?://[^\s]+", "[asset URL]", str(exc))
                    row.update(status="error", error=f"{type(exc).__name__}: {message}")
                if row['status'] == 'already_exists' and previous and previous['status'] in {'downloaded', 'already_exists'}:
                    records[key] = previous
                else:
                    records[key] = row
                    write_manifest(manifest_path, records, keys)
                completed.append(row)
            if on_progress is not None:
                on_progress(step, len(windows), period, completed)
    return folder, completed


def add_arguments(parser):
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--cadence", choices=CADENCES, default="monthly")
    parser.add_argument("--radius", type=int, default=5, help="Garmsar area radius in kilometers")
    parser.add_argument("--resolution", type=int, choices=(10, 20), default=10)
    parser.add_argument("--max-cloud", type=int, default=30)
    parser.add_argument("--orbit", choices=("Any", "ascending", "descending"), default="Any")
    parser.add_argument("--sensor", choices=("both", "optical", "radar"), default="both")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")


def run(args, parser):
    if not (2018 <= args.start_year <= args.end_year <= date.today().year):
        parser.error("monthly product years must be ordered and between 2018 and the current year")
    if not (2 <= args.radius <= 15 and 0 <= args.max_cloud <= 100):
        parser.error("radius must be 2–15 km and max cloud must be 0–100 percent")
    sensors = {"both": list(SENSORS), "optical": ["Sentinel-2"], "radar": ["Sentinel-1 SAR"]}[args.sensor]
    if args.dry_run:
        windows = list(acquisition_windows(args.start_year, args.end_year, args.cadence))
        print(f"{len(windows)} periods, {len(windows) * len(sensors)} possible products in {args.out}")
        print(", ".join(sensors))
        return 0
    folder, rows = download_time_series(args.start_year, args.end_year, args.cadence, args.radius,
                                        args.resolution, args.max_cloud, args.orbit, sensors, args.out)
    ready = sum(row["status"] in {"downloaded", "already_exists"} for row in rows)
    print(f"{ready}/{len(rows)} products ready. Manifest: {folder / 'manifest.csv'}")
    return int(ready != len(rows))


