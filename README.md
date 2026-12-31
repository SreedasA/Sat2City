# Sat2City3D

[![tests](https://github.com/SreedasA/Sat2City/actions/workflows/tests.yml/badge.svg)](https://github.com/SreedasA/Sat2City/actions/workflows/tests.yml)

Predicting building heights from a single RGB satellite image, and showing the result as a 3D city in the browser.

![Jacksonville test tile: predicted heights extruded over the satellite image](docs/media/demo_jacksonville.jpg)

*A Jacksonville tile that was not in the training set. The building outlines come from the dataset's reference footprints; the heights are predicted by the model.*

**[Open the 3D demo](https://sreedasa.github.io/Sat2City/)**: three DFC2019 test tiles in the browser, with the sun and water sliders. No install needed.

Height maps of cities usually come from stereo image pairs or LiDAR. I wanted to see how far a single image gets you. The project fine-tunes Depth Anything V2-Small [5] to predict height above ground for every pixel, takes the median height inside each building footprint, and extrudes the footprints into simple block models (LoD1). A CesiumJS viewer shows them with a sun-position slider for shadows and a water-level slider.

**Status (31 Dec 2026).** Training and evaluation run on both datasets below, and the API and viewer work for benchmark tiles. The split-leakage study and the city and dataset transfer tests are done. The model exports to ONNX, and uploaded images are resized to the training pixel size. An upload demo runs the model in the browser; it works locally and isn't published yet.

## What it can tell you

For a benchmark tile (uploaded imagery comes with caveats, see [Limitations](#limitations)):

- **How tall is each building, and how many floors?** One height per footprint, with floors counted at 3 m each. In cities like the training data a typical building is off by about 2.5 m, and 86% are within one floor of the reference. Buildings over 30 m are harder: 76% within one floor, and they come out too short on average.
- **Where do shadows fall?** The viewer's sun slider casts shadows from the predicted blocks for any time of day.
- **Which buildings are below a given water level?** The water slider colours buildings fully under water and those with only their lower floors wet. It compares heights only; there is no terrain or water flow.
- **How fast is it?** About 0.25 s for a 1024 × 1024 px DFC2019 tile (about 300 m across) on a laptop RTX 3050, or about 2 to 3 s on its CPU (see [ONNX export](#onnx-export)). Training config D takes about an hour on the same GPU.

## Results

Every test set is spatially separate from training, except model B in the leakage study, which breaks that rule on purpose.

<details>
<summary>Terms used in the tables</summary>

- **Height above ground (nDSM):** surface height minus terrain height, so a building's value is its own height, not its elevation above sea level.
- **Pixel size (GSD):** the ground distance one image pixel covers. 0.3 m for DFC2019, 0.5 m for DFC2023.
- **Per-building MAE:** for each building, the median predicted height inside its footprint is compared with the median reference height; the absolute differences are averaged. Footprints whose reference height is under 2 m are skipped.
- **Building-pixel RMSE:** root-mean-square error over every pixel inside a building. Large misses count more, so it is dominated by tall buildings.
- **Floors within ±1:** share of buildings whose floor count (height ÷ 3 m, rounded) is within one of the reference count.
- **Tile / block / city split:** how test data is kept away from training data: separate tile locations, separate spatial blocks within each city, or a whole city held out.
- **LoD1:** the simplest 3D city model. Each footprint is raised to one flat-roof height.

</details>

### DFC2023 Track 2 (11 cities, 0.5 m pixels)

Test tiles come from held-out spatial blocks. 170 tiles, 10,406 buildings, none overlapping a training tile (see the overlap note further down).

| Model | Per-building MAE (m) | Building-pixel RMSE (m) | Floors within ±1 |
|---|---|---|---|
| U-Net, ResNet-34 (24.5 M params) | 3.47 | 7.09 | 77% |
| Depth Anything V2-S, 5 epochs | 3.13 | 6.44 | 80% |
| **Depth Anything V2-S, config D** | **2.47** | **5.59** | **86%** |

Config D is the last of four training changes, each tested on validation data ([configs/train/p2](configs/train/p2/)): 30 epochs with a cosine schedule, height-weighted L1, doubled learning rates, and a small MSE term. Its row is the mean of two training seeds (2.45 and 2.49 m). Two seeds only show that run-to-run noise is small compared with the gaps in this table, not much more.

### New Delhi, a city the model never saw

Trained on the other 10 cities and tested on all 131 New Delhi tiles (5,010 buildings):

| | Per-building MAE (m) | Floors within ±1 |
|---|---|---|
| Config D, as trained | 5.76 | 50% |
| Config D × one scale factor fitted on 5 New Delhi tiles | 4.24 | 66% |

New Delhi's 8–12 storey apartment blocks come out at roughly half their height, and that was the first thing I looked into. Comparing predicted and reference heights building by building, the ratio stayed roughly constant across predicted heights, which points to a scale error rather than buildings the model fails to see.

To test that, I fitted one multiplier on 5 randomly chosen New Delhi tiles and scored the remaining 126, repeating the draw 50 times. The fitted factor is 1.48 ± 0.09, and error drops 26%. Fitting tiles are never scored. Excluding test tiles that overlap a fitting tile also changes nothing (4.23 m). The same procedure on cities the model was trained on gives a factor of 1.00 and no improvement. The catch is that the 5 tiles need *height* references (a LiDAR or stereo patch, or surveyed floor counts), not just footprints. The remaining gap to 2.47 m doesn't respond to scaling and probably needs training data that looks like New Delhi.

### DFC2019 / US3D (Jacksonville and Omaha, ~0.3 m pixels)

Split by tile, so all views of a test location are held out together.

| Model | RMSE (m) | Building-pixel RMSE (m) | Per-building MAE (m) |
|---|---|---|---|
| U-Net, ResNet-34 | 3.52 | 8.03 | 1.89 |
| U-Net, 518 px windows | 3.51 | 8.09 | 1.90 |
| Depth Anything V2-S, config D | 3.26 | 7.32 | 1.64 |
| **Depth Anything V2-S, config D, 518 px windows** | **2.91** | **5.94** | **1.48** |

The config D rows are means of three seeds (building-pixel RMSE 7.12, 7.35 and 7.50 m for whole tiles, 5.82, 5.74 and 6.25 m with windows); the U-Net was trained once.

"518 px windows" uses the same trained models but predicts each 1024 px tile in overlapping pieces the size of the training crops, and blends them. That cuts the building-pixel error by 19% and helps tall buildings most: the mean error on the few buildings over 30 m (17, counting repeat images of the same one) drops from about 21 to 12 m, still far too short. It doesn't help the U-Net, and a few locations get worse. I picked the size on validation tiles, where 518 and 770 px were practically tied (`scripts/window_check.py`). It takes nine model calls per tile instead of one, about 0.25 s instead of 0.13 s. The API, `sat2city.infer` and the demo now predict this way with DFC2019 models.

All other DFC2019 tables predict whole tiles, and use seed 0 unless they say otherwise.

For comparison, Depth2Elevation [6] reports 2.60 m RMSE for a direct Depth Anything fine-tune and 2.45 m for their method, both with the larger ViT-B encoder. Their paper splits the 2,783 images 2,226 / 557 but doesn't say whether the split is by location. DFC2019 has around 24 images of each location, taken on different dates and from different angles. If the split is by image, the same places appear in both train and test, and the two sets of numbers can't be compared directly. The next section measures how much that matters.

### How much does seeing the test locations help?

Two versions of the config D model, each trained three times (seeds 0, 1 and 2) on 1,997 DFC2019 images and scored on the same 205 test images of 14 locations. Model A never saw those locations. For model B, 200 of the training images were swapped for *other* images of them.

| | RMSE (m) | Building-pixel RMSE (m) | Per-building MAE (m) |
|---|---|---|---|
| A: test locations unseen | 3.28 | 7.41 (7.16, 7.45, 7.63) | 1.65 |
| B: other views of them in training | 2.83 | 6.19 (6.51, 6.22, 5.83) | 1.43 |

Means of three seeds, with the single runs in brackets. Every B run beats every A run on all three measures. On average the building-pixel error is 1.23 m (17%) lower, but the gap varies a lot between seeds: 0.65, 1.23 and 1.80 m. So an image-level split of DFC2019 would make a model look better than it is on new places. `scripts/leakage_compare.py` reproduces the comparison.

### Jacksonville to Omaha

All models are scored on the same 261 Omaha test images (13,759 buildings), from locations none of them has seen.

| Trained on | Building-pixel RMSE (m) | Per-building MAE (m) | Floors within ±1 |
|---|---|---|---|
| Jacksonville and Omaha (1,997 images) | 2.50 | 1.19 | 98% |
| Jacksonville and Omaha (852 images) | 2.88 | 1.59 | 95% |
| Jacksonville only (851 images) | 3.04 | 1.61 | 96% |

With the same number of training images, having seen Omaha makes little difference. Most of the drop from the first row comes from having less data, not from the new city. The two smaller models were trained once each. These test tiles are nearly all low houses, with no building over 30 m.

### Training on one dataset, testing on the other

Config D models, same test tiles as above. Images are used at their own pixel size; resizing them to the training pixel size first made little difference in one direction and was slightly worse in the other.

| Trained on | Tested on | Building-pixel RMSE (m) | Per-building MAE (m) | Bias on 10–30 m buildings (m) |
|---|---|---|---|---|
| DFC2019 | DFC2019 | 7.12 | 1.62 | −5.3 |
| DFC2023 | DFC2019 | 7.31 | 2.40 | −0.5 |
| DFC2023 | DFC2023 (seed 0) | 5.59 | 2.45 | −0.7 |
| DFC2019 | DFC2023 | 11.04 | 6.74 | −8.8 |

The DFC2019 model doesn't carry over to DFC2023. My best guess is the range of heights it saw: 95% of the buildings in the DFC2019 test tiles are under 10 m. Sensor and city style change too, so this test can't prove it. `scripts/cross_dataset_check.py` produces the numbers.

### Images with a different pixel size

The model judges height partly by how large things look, so an image with other pixels has to be resized first. To measure that alone, I resized 80 DFC2023 test tiles as if they had been taken at another pixel size. Per-building MAE in metres (trained at 0.5 m):

| Image pixel size | As it is | Resized to 0.5 m first |
|---|---|---|
| 0.3 m (interpolated) | 2.81 | 2.47 |
| 0.5 m | 2.47 | 2.47 |
| 0.75 m | 3.84 | 2.48 |
| 1.0 m | 5.14 | 2.53 |
| 1.5 m | 12.57 | 2.78 |

The API and `sat2city.infer` now do this. It corrects pixel size only, not a different sensor or city (`scripts/resample_check.py`).

## ONNX export

`scripts/export_onnx.py` writes FP32, FP16 and INT8 versions with a fixed input size. Accuracy is on the full test set of each dataset; time is the model call alone on my laptop (RTX 3050, and its CPU).

| Version | File | DFC2023 building-pixel RMSE (m) | DFC2019 building-pixel RMSE (m) | GPU, 518 / 1022 px (ms) | CPU, 518 / 1022 px (ms) |
|---|---|---|---|---|---|
| PyTorch | 99 MB | 5.59 | 7.12 | 25 / 129 | 407 / 2829 |
| ONNX FP32 | 100 MB | 5.59 | 7.12 | 62 / 462 | 322 / 2254 |
| ONNX FP16 | 51 MB | 5.59 | 7.12 | 29 / 126 | – |
| ONNX INT8 | 36 MB | 5.64 | 7.21 | – | 256 / 1927 |

FP16 on a GPU is as accurate as PyTorch and about as fast. INT8 on a CPU takes about a third less time than PyTorch and adds about 1% error. The standard export was much slower: it spells attention out as separate steps, with a mask and a NaN check that do nothing here. The script exports each attention layer as ONNX Runtime's own operator instead.

## Where it fails

- **Tall buildings come out too short.** Above 60 m, predictions are about 40% of the true height. Configs A–D halved the error on 30 m+ buildings (7.5 → 3.8 m) but didn't remove the bias. I haven't fixed this yet.
- **Bridges and elevated roads** are predicted close to ground level, about 6 m too low. Trees are slightly under-predicted.
- **Gaofen-2 imagery in New Delhi** is much worse (12.1 m vs 5.6 m for SuperView-1). The training set has only 47 Gaofen-2 tiles, all from Brasília.

`scripts/failure_gallery.py` produces these numbers and the image panels behind them.

## Problems I found in my own evaluation

- **A U-Net that "learned" 170 m towers.** On DFC2019, validation RMSE climbed from 4.2 to 12.8 m while training loss kept falling, and a third of the bad pixels sat in the bottom rows of each tile. The model only padded the bottom and right edges, by 26 px on training crops but just 2 px on full evaluation tiles. Padding all sides symmetrically brought the same checkpoint back to 3.55 m.
- **Overlapping "held-out" tiles.** DFC2023 tiles are 256 m wide but their centres are only about 120 m apart, and I had assigned blocks by tile centre. A check found that 40% of the test tiles overlapped a training tile. Those tiles weren't actually easier, and re-scoring on the 170 clean tiles changed no conclusion (2.48 → 2.45 m for seed 0). All DFC2023 numbers above use the clean tiles.
- **Wrong pixel size for DFC2019.** I had taken 1.3 m from my early research notes, but that is the multispectral band resolution. The files don't record it, so I measured cars (~15 px) and parking bays (~8 px) on the images, which gives about 0.3 m. Heights and metrics were unaffected. The 3D view had been drawing buildings four times too wide.

Each is written up with the numbers in [docs/LOG.md](docs/LOG.md).

## How it works

1. **Data.** Splits by tile, spatial block or city are fixed in JSON files (`configs/splits/`), so every run is scored on the same tiles.
2. **Model.** Depth Anything V2-Small fine-tuned end to end (lower learning rate on the encoder) to output height in metres. Loss: L1 + scale-invariant log + gradient terms, with L1 weighted towards tall pixels and a small MSE term. Trained in bf16. The checkpoint is picked on validation building RMSE plus error on buildings ≥ 10 m.
3. **Evaluation.** Pixel, building-pixel, per-building and floor-count metrics, broken down by height (`src/sat2city/eval/`).
4. **3D.** Per-building median height → GeoJSON LoD1 → CesiumJS viewer (`web/`).
5. **Serving.** FastAPI (`api/`) predicts a benchmark tile or an uploaded image.

## Run it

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

Analysis scripts (`calibration_check.py`, `failure_gallery.py`, `check_split_overlap.py`, `cross_dataset_check.py`, `leakage_compare.py`, `resample_check.py`, `evaluate_run.py`) are listed in [configs/train/p3/README.md](configs/train/p3/README.md).

## Limitations

- Heights are least reliable for very tall buildings and for cities that look unlike the training data.
- The 3D blocks for benchmark tiles use reference footprints. Uploaded images only get footprints thresholded from the height map, and they are rough.
- Uploaded images are resized to the training pixel size, which needs a georeferenced file or a `gsd` value. Without either, the heights shouldn't be trusted.
- The water-level slider compares water height with building height. It is not a flood model.
- DFC2019 images have no georeference, so the demo places them at an approximate location.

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

## Data and licences

- **DFC2019 / US3D**, IEEE DataPort, CC-BY [1, 2]. The static demo in `web/demo/` uses three of its test tiles.
- **DFC2023 Track 2**, IEEE DataPort, used under the contest terms and conditions [3, 4]. The terms don't state a licence for redistribution, so no DFC2023 imagery, labels or trained weights are included here.
- **Depth Anything V2-Small**, Apache-2.0 [5].

## Acknowledgements

Thanks to JHU/APL and IARPA for the DFC2019 / US3D data, to the Aerospace Information Research Institute (Chinese Academy of Sciences), Universität der Bundeswehr München and GEOVIS Earth Technology for the DFC2023 data, and to the IEEE GRSS Image Analysis and Data Fusion Technical Committee for organising both contests.

## References

1. B. Le Saux, N. Yokoya, R. Hänsch and M. Brown, "2019 IEEE GRSS Data Fusion Contest: Large-Scale Semantic 3D Reconstruction," *IEEE Geoscience and Remote Sensing Magazine*, vol. 7, no. 4, pp. 33–36, 2019. doi:[10.1109/MGRS.2019.2949679](https://doi.org/10.1109/MGRS.2019.2949679)
2. M. Bosch, K. Foster, G. Christie, S. Wang, G. D. Hager and M. Brown, "Semantic Stereo for Incidental Satellite Images," *IEEE Winter Conference on Applications of Computer Vision (WACV)*, pp. 1524–1532, 2019. doi:[10.1109/WACV.2019.00167](https://doi.org/10.1109/WACV.2019.00167)
3. 2023 IEEE GRSS Data Fusion Contest. Online: [www.grss-ieee.org/technical-committees/image-analysis-and-data-fusion/](https://www.grss-ieee.org/technical-committees/image-analysis-and-data-fusion/). Dataset doi:[10.21227/mrnt-8w27](https://doi.org/10.21227/mrnt-8w27)
4. X. Huang, L. Ren, C. Liu, Y. Wang, H. Yu, M. Schmitt, R. Hänsch, X. Sun, H. Huang and H. Mayer, "Urban Building Classification (UBC) – A Dataset for Individual Building Detection and Classification from Satellite Imagery," *IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, pp. 1413–1421, 2022. doi:[10.1109/CVPRW56347.2022.00147](https://doi.org/10.1109/CVPRW56347.2022.00147)
5. L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng and H. Zhao, "Depth Anything V2," *Advances in Neural Information Processing Systems (NeurIPS)*, 2024. arXiv:[2406.09414](https://arxiv.org/abs/2406.09414)
6. Z. Hong, T. Wu, Z. Xu and W. Zhao, "Depth2Elevation: Scale Modulation With Depth Anything Model for Single-View Remote Sensing Image Height Estimation," *IEEE Transactions on Geoscience and Remote Sensing*, vol. 63, 2025. doi:[10.1109/TGRS.2025.3564820](https://doi.org/10.1109/TGRS.2025.3564820)
