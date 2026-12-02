# Garmsar satellite workspace

Start with `code/garmsar.py`. It downloads annual optical composites, monthly optical and radar scenes, or OSCD. It also runs the built-up expansion workflow directly on the local annual composites.

## Run in PowerShell

From `organized/`, set up Python 3.12 and run the workflow.

```powershell
if (!(Test-Path .venv)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe code/garmsar.py --help
.\.venv\Scripts\python.exe code/garmsar.py expansion --from-year 2020 --to-year 2025
```

The expansion command reads the two annual reflectance GeoTIFFs and writes a report, preview, model, and GIS layers to `data/garmsar/expansion/2020_2025`. By default it trains on spectral heuristics. Supply independent local training and evaluation labels to measure accuracy. Run `code/garmsar.py expansion --help` for label options and for using your own aligned pair.

### Download or check data

```powershell
.\.venv\Scripts\python.exe code/garmsar.py annual --dry-run
.\.venv\Scripts\python.exe code/garmsar.py annual
.\.venv\Scripts\python.exe code/garmsar.py monthly --dry-run
.\.venv\Scripts\python.exe code/garmsar.py monthly
.\.venv\Scripts\python.exe code/garmsar.py oscd --verify
```

- The annual archive contains nine harmonized, cloud-masked Sentinel-2 composites from June–September 2017–2025. Use `annual --gee-project YOUR_PROJECT` if years need downloading. Complete local years can be used without signing in.
- The monthly archive contains 144 Garmsar GeoTIFFs from 2020–2025, one Sentinel-2 scene and one Sentinel-1 RTC scene per month. Some scenes only partially cover the area. For different settings or dates, choose a new `--out` directory. A cached TIFF's scene ID must match its manifest entry before the downloader will reuse it.
- Run `oscd` without `--verify` to fetch missing archives and extract the benchmark. LEVIR-CC is supplied as a local archive.
- The Streamlit app uses the same monthly downloader. On this computer, it runs with `py -3 -m streamlit run code/monthly_app.py`. To use a new virtual environment, install `streamlit` there and run the same module with that environment's Python.

## Folder map

| Folder | Contents |
| --- | --- |
| `code/` | Main workflow, shared download backends, Streamlit entry point, and tests |
| `code/research/` | OSCD experiments and the December optical/radar analyses |
| `code/vlm/` | Original IR-MAD, DINO, FastAPI, and Ollama tools for separate scene inputs |
| `data/` | Garmsar, OSCD, LEVIR-CC, model checkpoints, and research outputs |
| `docs/` | Research instructions and proposal |
| `reference/` | Upstream urban-segmentation notebooks and examples |
| `garbage/` | Recoverable caches, duplicate files, legacy code, and mixed-coordinate exports |

Run the OSCD research commands from this folder. See [OSCD setup](docs/OSCD_SETUP.md) and the other guides in `docs/`. Install `requirements-vlm.txt` for the optional VLM tools, then run their modules from `code/`, for example `python -m vlm.run_all --help`. The model-assisted expansion options are in `requirements-foundation.txt`.

Git ignores `data/` and `garbage/`. The old workspace locations are preserved under `garbage/superseded_workspace/`, including the mixed-coordinate `output/raw`, `output/prep`, and `output/pred`.
