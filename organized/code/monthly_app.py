"""Streamlit interface for the Garmsar scene downloader."""
from datetime import date

import streamlit as st

from monthly_products import DEFAULT_OUTPUT, download_time_series

st.set_page_config(page_title="Garmsar: 6-year satellite time series", page_icon="🛰️")
st.title("Garmsar · 6-year satellite time series")
st.write("Download Sentinel-2 multispectral bands and Sentinel-1 SAR (VV/VH) for **Garmsar, Iran**.")

max_start = date.today().year - 5
start_year = st.number_input("First year (six consecutive years)", min_value=2018, max_value=max_start, value=min(2020, max_start), step=1)
cadence = st.selectbox("Sampling frequency", ["Monthly", "Quarterly", "Yearly (June–September)"], index=0)
frequency_count = {"Monthly": 72, "Quarterly": 24, "Yearly (June–September)": 6}[cadence]
st.caption(f"Coverage: {start_year}–{start_year + 5} · {frequency_count} observations per selected sensor (when available).")

sensors = []
col1, col2 = st.columns(2)
with col1:
    if st.checkbox("Sentinel-2 (12 bands + SCL)", value=True):
        sensors.append("Sentinel-2")
with col2:
    if st.checkbox("Sentinel-1 SAR (VV, VH)", value=True):
        sensors.append("Sentinel-1 SAR")

with st.expander("Download settings"):
    radius = st.slider("Radius around Garmsar (km)", 2, 15, 5)
    resolution = st.selectbox("Output pixel size", [10, 20], index=0, format_func=lambda v: f"{v} m")
    cloud_limit = st.slider("Maximum Sentinel-2 scene cloudiness (%)", 0, 100, 30)
    orbit = st.selectbox("Sentinel-1 orbit direction", ["Any", "ascending", "descending"], index=0)
    base_dir = st.text_input("Output folder (on the computer running Streamlit)", str(DEFAULT_OUTPUT))

if cadence == "Monthly":
    st.info("Monthly mode can produce **144 GeoTIFFs** (72 Sentinel-2 + 72 SAR). Files are saved directly to disk, not packed into one large ZIP.")

if st.button("Download 6-year time series", type="primary", disabled=not sensors):
    if not base_dir.strip():
        st.error("Enter an output folder.")
    else:
        progress = st.progress(0)
        status = st.empty()
        try:
            def update(step, total, period, records):
                progress.progress(step / total)
                completed = sum(row["status"] in ("downloaded", "already_exists") for row in records)
                status.write(f"{step}/{total} periods · {period} · {completed} image files saved/found")

            output, manifest = download_time_series(
                int(start_year), int(start_year) + 5, cadence.lower().split()[0], radius, resolution, cloud_limit,
                orbit, sensors, base_dir, update,
            )
            success = sum(row["status"] in ("downloaded", "already_exists") for row in manifest)
            errors = sum(row["status"] == "error" for row in manifest)
            missing = sum(row["status"] == "no_scene" for row in manifest)
            summary = f"{success} image files ready in {output}. Missing periods: {missing}. Errors: {errors}."
            if errors or missing:
                st.warning(summary)
                st.write("Review `manifest.csv` and rerun with the same settings to retry.")
            else:
                st.success(summary)
                st.write("See `manifest.csv` for acquisition dates and scene IDs.")
        except Exception as exc:
            st.error(f"Unable to start: {type(exc).__name__}: {exc}")

st.caption("Source: Microsoft Planetary Computer. Internet required. Each period selects one scene, not a composite. "
           "SCL can be used to mask clouds before analysis. 2026 may be a partial year.")
