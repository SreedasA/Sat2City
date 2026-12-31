# Results in detail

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

## DFC2023 Track 2 (11 cities, 0.5 m pixels)

Test tiles come from held-out spatial blocks. 170 tiles, 10,406 buildings, none overlapping a training tile (see the overlap note further down).

| Model | Per-building MAE (m) | Building-pixel RMSE (m) | Floors within ±1 |
|---|---|---|---|
| U-Net, ResNet-34 (24.5 M params) | 3.47 | 7.09 | 77% |
| Depth Anything V2-S, 5 epochs | 3.13 | 6.44 | 80% |
| **Depth Anything V2-S, config D** | **2.47** | **5.59** | **86%** |

Config D is the last of four training changes, each tested on validation data ([configs/train/p2](../configs/train/p2/)): 30 epochs with a cosine schedule, height-weighted L1, doubled learning rates, and a small MSE term. Its row is the mean of two training seeds (2.45 and 2.49 m). Two seeds only show that run-to-run noise is small compared with the gaps in this table, not much more.

## New Delhi, a city the model never saw

Trained on the other 10 cities and tested on all 131 New Delhi tiles (5,010 buildings):

| | Per-building MAE (m) | Floors within ±1 |
|---|---|---|
| Config D, as trained | 5.76 | 50% |
| Config D × one scale factor fitted on 5 New Delhi tiles | 4.24 | 66% |

New Delhi's 8–12 storey apartment blocks come out at roughly half their height, and that was the first thing I looked into. Comparing predicted and reference heights building by building, the ratio stayed roughly constant across predicted heights, which points to a scale error rather than buildings the model fails to see.

To test that, I fitted one multiplier on 5 randomly chosen New Delhi tiles and scored the remaining 126, repeating the draw 50 times. The fitted factor is 1.48 ± 0.09, and error drops 26%. Fitting tiles are never scored. Excluding test tiles that overlap a fitting tile also changes nothing (4.23 m). The same procedure on cities the model was trained on gives a factor of 1.00 and no improvement. The catch is that the 5 tiles need *height* references (a LiDAR or stereo patch, or surveyed floor counts), not just footprints. The remaining gap to 2.47 m doesn't respond to scaling and probably needs training data that looks like New Delhi.

## DFC2019 / US3D (Jacksonville and Omaha, ~0.3 m pixels)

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

For comparison, [Depth2Elevation](https://doi.org/10.1109/TGRS.2025.3564820) reports 2.60 m RMSE for a direct Depth Anything fine-tune and 2.45 m for their method, both with the larger ViT-B encoder. Their paper splits the 2,783 images 2,226 / 557 but doesn't say whether the split is by location. DFC2019 has around 24 images of each location, taken on different dates and from different angles. If the split is by image, the same places appear in both train and test, and the two sets of numbers can't be compared directly. The next section measures how much that matters.

## How much does seeing the test locations help?

Two versions of the config D model, each trained three times (seeds 0, 1 and 2) on 1,997 DFC2019 images and scored on the same 205 test images of 14 locations. Model A never saw those locations. For model B, 200 of the training images were swapped for *other* images of them.

| | RMSE (m) | Building-pixel RMSE (m) | Per-building MAE (m) |
|---|---|---|---|
| A: test locations unseen | 3.28 | 7.41 (7.16, 7.45, 7.63) | 1.65 |
| B: other views of them in training | 2.83 | 6.19 (6.51, 6.22, 5.83) | 1.43 |

Means of three seeds, with the single runs in brackets. Every B run beats every A run on all three measures. On average the building-pixel error is 1.23 m (17%) lower, but the gap varies a lot between seeds: 0.65, 1.23 and 1.80 m. So an image-level split of DFC2019 would make a model look better than it is on new places. `scripts/leakage_compare.py` reproduces the comparison.

## Jacksonville to Omaha

All models are scored on the same 261 Omaha test images (13,759 buildings), from locations none of them has seen.

| Trained on | Building-pixel RMSE (m) | Per-building MAE (m) | Floors within ±1 |
|---|---|---|---|
| Jacksonville and Omaha (1,997 images) | 2.50 | 1.19 | 98% |
| Jacksonville and Omaha (852 images) | 2.88 | 1.59 | 95% |
| Jacksonville only (851 images) | 3.04 | 1.61 | 96% |

With the same number of training images, having seen Omaha makes little difference. Most of the drop from the first row comes from having less data, not from the new city. The two smaller models were trained once each. These test tiles are nearly all low houses, with no building over 30 m.

## Training on one dataset, testing on the other

Config D models, same test tiles as above. Images are used at their own pixel size; resizing them to the training pixel size first made little difference in one direction and was slightly worse in the other.

| Trained on | Tested on | Building-pixel RMSE (m) | Per-building MAE (m) | Bias on 10–30 m buildings (m) |
|---|---|---|---|---|
| DFC2019 | DFC2019 | 7.12 | 1.62 | −5.3 |
| DFC2023 | DFC2019 | 7.31 | 2.40 | −0.5 |
| DFC2023 | DFC2023 (seed 0) | 5.59 | 2.45 | −0.7 |
| DFC2019 | DFC2023 | 11.04 | 6.74 | −8.8 |

The DFC2019 model doesn't carry over to DFC2023. My best guess is the range of heights it saw: 95% of the buildings in the DFC2019 test tiles are under 10 m. Sensor and city style change too, so this test can't prove it. `scripts/cross_dataset_check.py` produces the numbers.

## Images with a different pixel size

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

Each is written up with the numbers in [docs/LOG.md](LOG.md).
