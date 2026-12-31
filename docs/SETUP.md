# Setup and usage

Python 3.11 and an NVIDIA GPU for training (inference also runs on CPU). Data lives outside the repo: set `SAT2CITY_DATA` to a folder of your choice (default in `configs/paths.yaml`).

```bash
python -m venv venv
venv/Scripts/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
venv/Scripts/python -m pip install -r requirements.txt -e .
venv/Scripts/python -m pytest -q
```

The tests need no data or GPU.

**Get the data.** Both datasets are on IEEE DataPort and need a free IEEE account; DFC2023 also needs access to the archived contest.

- DFC2019 Track 1 ([doi:10.21227/c6tm-vw12](https://doi.org/10.21227/c6tm-vw12)): extract `Train-Track1-RGB.zip` and `Train-Track1-Truth.zip` so that all `*_RGB.tif`, `*_AGL.tif` and `*_CLS.tif` files sit in `$SAT2CITY_DATA/processed/dfc19/`.
- DFC2023 Track 2 ([doi:10.21227/mrnt-8w27](https://doi.org/10.21227/mrnt-8w27)): extract `track2.zip` to `$SAT2CITY_DATA/processed/dfc23/track2/` (folders `rgb/` and `dsm/` plus `buildings_only_train.json`).

The train/test splits are already in `configs/splits/`.

Train:

```bash
python -m sat2city.train --config configs/train/p2/d_mse.yaml --dataset dfc23 --split block --run-name my_run
```

The run goes to `$SAT2CITY_DATA/runs/my_run/`, and test metrics are written there at the end.

**Reproduce the DFC2023 table** (score the run on the 170 clean test tiles):
```bash
python scripts/evaluate_run.py my_run --split block_clean --n-test 170
```

**Predict on your own image** (RGB GeoTIFF; pass `--gsd` if it has no georeference; footprints come from thresholding the height map):
```bash
python -m sat2city.infer --checkpoint $SAT2CITY_DATA/runs/my_run/best.pt --image my_image.tif --footprints height --out out/buildings.geojson
```

**Export to ONNX** (then use a file from `runs/my_run/onnx/` anywhere a `best.pt` is accepted):
```bash
python scripts/export_onnx.py my_run
```

Serve and view:

```bash
SAT2CITY_CKPT=<data>/runs/my_run/best.pt uvicorn api.main:app --port 8000
python -m http.server 8765 --directory web
# then open http://localhost:8765/?api=http://127.0.0.1:8000
```

Without `?api=`, `web/index.html` loads the static DFC2019 demo in `web/demo/`.

**Upload demo** (the model runs in the browser, no API needed):

```bash
python scripts/export_onnx.py my_run --size 518
python scripts/build_space.py --run my_run
python -m http.server 8765 --directory web
```

Open http://127.0.0.1:8765, choose an image and enter its pixel size. It uses WebGPU if the browser has it and the CPU otherwise: about 5 s or 30 s for a 300 m tile on my laptop. `build_space.py` accepts DFC2019 runs only and also writes a folder that can be uploaded as a static Hugging Face Space.

Analysis scripts (`calibration_check.py`, `failure_gallery.py`, `check_split_overlap.py`, `cross_dataset_check.py`, `leakage_compare.py`, `resample_check.py`, `evaluate_run.py`) are listed in [configs/train/p3/README.md](../configs/train/p3/README.md).

## Repository layout

```
src/sat2city/   data loaders, models and losses, metrics, training, inference, LoD1 export
api/            FastAPI service
web/            CesiumJS viewer and static DFC2019 demo (+ two early feasibility pages)
configs/        training configs (one change per experiment) and split files
scripts/        dataset inspection, baselines, analysis, demo export
tests/          unit tests (metrics, splits, losses, API, LoD1, training utilities)
docs/           DATA (datasets and licences), DECISIONS, LOG (lab notebook), RESEARCH (related work)
```
