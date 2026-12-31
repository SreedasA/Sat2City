# Lab notebook

Dated record of every run and analysis, including the wrong turns (they are marked, not deleted).
Terms used below: **Phases 0–4** are the project stages (groundwork, end-to-end, core model, research + 3D, ship).
**Gates G0–G3** are go/no-go checks at the end of each phase. **S1–S7** are the success criteria: S1 pixel accuracy on a
leak-free split, S2 per-building / floor accuracy, S3 cross-city and cross-dataset drop, S4 split-leakage gap,
S5 synthetic-data label efficiency, S6 ONNX deployment accuracy, S7 failure analysis. **D1, D2, …** refer to
[DECISIONS.md](DECISIONS.md).

## 2026-11-17 · Phase 0 (Groundwork) → v0.1

**Environment**
- venv on `S:\sat2city-data\venv`; Python 3.11.9; torch 2.14.1+cu126 (RTX 3050 Laptop, 4 GiB, bf16 ok); `requirements.lock` frozen.
- Problems fixed:
  - pip timed out on the 2.6 GB wheel → downloaded with curl (resumable).
  - A parallel install pulled in CPU torch 2.15 → clean reinstall from the local wheel.
  - numpy/scipy/rasterio pins needed Python 3.12 → re-pinned (D7).
  - onnxruntime-gpu needs CUDA 13 → CPU onnxruntime (D6).
- 19/19 unit tests pass (metrics, splits, LoD1, DFC23 RLE/polygons).

**Data** (all in `S:\sat2city-data\raw`, extracted to `processed/`)
- DFC19 Track 1:
  - 2,783 RGB/AGL/CLS triplets, 1024², JAX 1,015 / OMA 1,768.
  - **108 tiles, views per tile min 1 / median 24 / max 43.**
  - Not georeferenced (identity transform, no CRS/RPC).
  - AGL in m, no NaNs, range −2.9…137 m; building px p50 5.9 m / p99 46 m.
  - CLS share: ground 65%, trees 15%, building 15%, water 3%, bridge 1%, unlabeled 1%.
- DFC23 Track 2 train:
  - 1,773 tiles, 512², 0.5 m, UTM-georeferenced, 11 cities incl. **New Delhi (131)**.
  - nDSM 0…83 m.
  - 125k footprints; 17% have a reference median < 2 m (D10).

**Splits** (`configs/splits/`)
- DFC19:
  - `random_image` 1948/418/417, with **96 tiles shared between train and test** (leaky by design).
  - `tile` 1997/376/410 (0 shared).
  - `cross_city_jax2oma` 851/164/1768 (0 shared).
- DFC23:
  - `random_tile` 1241/266/266
  - `block` 1214/277/282
  - `cross_city` (New Delhi test) 1375/267/131

**Profiling (DAv2-S fine-tune, bf16):** 518², batch 4: 2.05 GiB, ~12 img/s. With gradient checkpointing: 1.1 GiB, ~10 img/s (D8).

**Quick tests**
- ONNX: FP32/FP16/INT8 export ok. CPU: FP32 1.2 s/518², FP16 rel. err 0.04%, INT8 rel. err 5.1% (D6).
- Cesium 1.146: extruded entities cast moving sun shadows; flood colouring works; 0 ion requests. The water surface doesn't render (Phase 1).
- LoD1 on real data: New Delhi, 4 tiles → 991 buildings, 0.35 s/tile for non-ML steps, rendered on the globe with shadows + flood stats.

**Baselines** (150 test images each; "oracle" uses GT per image, not deployable)

| Dataset/split | Baseline | MAE | RMSE | B-RMSE | bld MAE | floor ±1 |
|---|---|---|---|---|---|---|
| DFC19 tile | zero | 2.12 | 5.42 | 12.93 | 4.82 | 0.90 |
| | train mean | 3.76 | 5.15 | 10.97 | 1.97 | 0.90 |
| | DAv2 global | 3.63 | 5.23 | 9.99 | 2.58 | 0.89 |
| | DAv2 oracle | 2.10 | 3.91 | 8.27 | 2.58 | 0.92 |
| DFC23 block | zero | 4.89 | 10.79 | 19.07 | 12.68 | 0.30 |
| | train mean | 7.19 | 9.64 | 15.04 | 7.74 | 0.54 |
| | DAv2 global | 6.78 | 9.42 | 13.82 | 7.09 | 0.49 |
| | DAv2 oracle | 5.32 | 8.18 | 12.09 | 6.74 | 0.42 |

**Observations**
1. Zero-shot DAv2 is barely better than predicting the mean, even with oracle scaling → fine-tuning is essential (D11).
2. DFC19 per-building metrics are dominated by many low houses (train-mean gets 1.97 m MAE) → **report per-building errors by height bin and building size**. Never quote a single per-building number for DFC19.
3. DFC19 views are not georeferenced → globe placement uses DFC23 (UTM). DFC19 is shown in an approximate local frame.

**Gate G0: PASS.** Data loaded and licences recorded; splits by tile/block are leak-free; evaluation tests pass; every quick test has a decided path.

## 2026-11-17 · Phase 1 (rough end-to-end version) → v0.2 in progress

**Built:**
- `sat2city.train`: crops at native resolution + rot/flip/photometric augmentation; L1 + SiLog(log1p) + gradient loss; AdamW (encoder 5e-6 / head 5e-5); bf16; MLflow (sqlite); best checkpoint by val building RMSE; test on the baseline sample.
- `sat2city.infer`: tiled prediction with blending → height GeoTIFF → LoD1 GeoJSON.
- `api/main.py`: `/health`, `/predict`, `/benchmark/{ds}/{tile}`, `/…/image.png`.
- `web/index.html`: image drape, rise / sun / flood sliders, stats.
- Tests: 31 pass.

**Results (DAv2-S, 5 epochs; test = same deterministic sample as the baselines)**

| Dataset / split | MAE | RMSE | SI | B-RMSE | bld MAE | floor ±1 | bias 10–30 m | bias 30+ m |
|---|---|---|---|---|---|---|---|---|
| DFC19 tile (leak-free) | 1.26 | 3.38 | 0.68 | 7.69 | 2.06 | 0.93 | −7.70 | −25.6 (n=17) |
| DFC19 random_image (leaky) | 1.77 | 4.23 | 0.62 | 8.52 | 1.94 | – | −5.61 | −31.7 (n=42) |
| DFC23 block | 2.30 | 5.74 | 0.60 | 7.89 | 3.28 | 0.79 | −1.93 | −9.95 |
| DFC23 cross-city (New Delhi unseen) | 1.93 | 5.38 | 0.67 | 10.02 | 6.15 | 0.48 | −6.96 | −19.4 |

Baselines for comparison: DFC19 train-mean RMSE 5.15 / B-RMSE 10.97; DFC23 train-mean 9.64 / 15.04.

**Observations**
1. Fine-tuning beats every baseline on every dataset after only 5 epochs (~9–16 min per run).
2. DFC23 block per-building MAE of 3.28 m is already in the range of published results on other datasets (3.23–3.3 m).
3. **New Delhi held out:** per-building MAE nearly doubles (3.28 → 6.15 m) and floor ±1 falls from 0.79 → 0.48. This is the honest generalisation gap (S3).
4. Tall buildings are under-predicted everywhere → the Phase 2 target (D14).
5. Random vs tile comparison is confounded by test content → controlled S4 design (D13).

**Viewer fixes:**
- Sun time is set from the tile longitude (D15).
- Image layer clipped to the tile, and a 1-px transparent PNG border stops Cesium smearing edge texels across the globe.
- The water surface now renders (extruded polygon with a CallbackProperty height).

## 2026-11-18 · Phase 2 run A: `p2a_dfc23_block` (offline run via `scripts\train.cmd`)

Config `p2/a_long.yaml`: 30 epochs, cosine LR (1-epoch warm-up), tall-aware selection; otherwise identical to Phase 1. Took 53 min (~106 s/epoch). Best checkpoint at epoch 24 (select 8.73).

| DFC23 block test (150 tiles, 9,284 buildings) | MAE | RMSE | SI | δ1 | B-RMSE | bld MAE | floor ±1 | 10–30 m MAE / bias | 30+ m MAE / bias (n=369) |
|---|---|---|---|---|---|---|---|---|---|
| Train-mean baseline | 7.19 | 9.64 | 1.00 | 0.11 | 15.04 | 7.74 | 0.54 | – | – |
| Phase 1 (5 ep, constant LR) | 2.30 | 5.74 | 0.60 | 0.40 | 7.89 | 3.28 | 0.79 | 3.50 / −1.93 | 10.04 / −9.95 |
| **Phase 2-A (30 ep, cosine)** | **1.90** | **5.14** | **0.53** | **0.50** | **7.18** | **2.79** | **0.84** | 3.24 / −1.77 | **7.23 / −6.92** |

**Findings**
1. Longer training improves every metric: RMSE −10%, building RMSE −9%, per-building MAE −15% (3.28 → 2.79 m), floor ±1 79 → 84%.
2. Tall buildings improve most: 30 m+ MAE 10.0 → 7.2 m and bias −9.9 → −6.9 m. **They are still clearly under-predicted.** The 10–30 m bias barely moved (−1.9 → −1.8 m).
3. Validation plateaus after ~epoch 20 (select score 8.7–9.0 while training loss keeps falling). More epochs at this recipe won't fix the remaining bias → run **B (height-weighted loss)** next, as planned.
4. 2.79 m per-building MAE is below the ~3.2–3.3 m reported on *other* datasets (not directly comparable).

## 2026-11-19 · Phase 2 run B: `p2b_dfc23_block` (offline run)

Config `p2/b_tall_weight.yaml` = A + height-weighted L1 (`w_tall: 1.0`, ref 10 m, cap 5). This is the **only** config difference from A. Took 54 min; best checkpoint at epoch 24.

| DFC23 block test | MAE | RMSE | δ1 | <1 m | B-RMSE | B-bias | bld MAE | floor ±1 | <10 m MAE / bias | 10–30 m MAE / bias | 30+ m MAE / bias |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A (30 ep, cosine) | **1.90** | **5.14** | 0.50 | **0.70** | 7.18 | −1.06 | 2.79 | 0.84 | **2.06** / −0.81 | 3.24 / −1.77 | 7.23 / −6.92 |
| **B (A + w_tall)** | 2.06 | 5.32 | **0.53** | 0.68 | **7.10** | **−0.28** | **2.65** | **0.85** | 2.11 / **−0.41** | **2.94 / −1.27** | **6.32 / −5.63** |

**Findings**
1. **Building metrics improve**, and the weighting did what it was meant to: per-building MAE −5% (2.79 → 2.65 m), 10–30 m MAE −9%, 30 m+ MAE −13% (7.23 → 6.32 m). Building-pixel bias is almost gone (−1.06 → −0.28 m).
2. **Trade-off:** all-pixel MAE +8% (1.90 → 2.06), RMSE +3%, and overall bias turned slightly positive (+0.17 m). Likely cause: more weight on tall targets pushes up other tall-ish pixels too (trees, edges).
3. **Tall buildings are still under-predicted** (−5.6 m above 30 m), but the gap is shrinking: −9.9 (P1) → −6.9 (A) → −5.6 (B).
4. Caveat: one seed per config, one 150-tile test sample. Differences of 3–13% are suggestive, not conclusive. Repeat the best config with a second seed before Phase 2 is closed.

**Decision:** B is the current best for the project goal (building heights / LoD1). C (higher LR) builds on B as planned.

## 2026-11-19 · Phase 2 run C: `p2c_dfc23_block` (offline run)

Config `p2/c_higher_lr.yaml` = B + 2× learning rates (encoder 5e-6 → 1e-5, head 5e-5 → 1e-4). These are the **only** config differences from B. Took 54 min; best checkpoint at epoch 21.

| DFC23 block test | MAE | RMSE | δ1 | bias | B-RMSE | B-bias | bld MAE | floor ±1 | <10 m MAE / bias | 10–30 m MAE / bias | 30+ m MAE / bias |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A (30 ep) | **1.90** | **5.14** | 0.50 | −0.40 | 7.18 | −1.06 | 2.79 | 0.84 | 2.06 / −0.81 | 3.24 / −1.77 | 7.23 / −6.92 |
| B (A + w_tall) | 2.06 | 5.32 | 0.53 | +0.17 | 7.10 | −0.28 | 2.65 | 0.85 | 2.11 / −0.41 | 2.94 / −1.27 | 6.32 / −5.63 |
| **C (B + 2× LR)** | 2.03 | 5.25 | **0.56** | +0.30 | **6.92** | **−0.01** | **2.48** | **0.87** | **2.03 / +0.05** | **2.69 / −0.90** | **5.97 / −5.11** |

Validation select score (lower = better): best A 8.73 / B 8.65 / **C 8.32**; mean of last 5 epochs 8.95 / 8.71 / **8.57**. Epoch-to-epoch noise over the last 10 epochs is σ ≈ 0.13, so C's gain is about 1–3 σ: probably real, not conclusive.

**Findings**
1. **C is best on every building metric:** per-building MAE −6% vs B (2.65 → 2.48 m), 10–30 m MAE −9%, 30 m+ MAE −6%. Building-pixel bias is now ~0. Floors ±1: 87%.
2. **All-pixel metrics sit between A and B** (MAE 2.03, RMSE 5.25), but overall bias keeps creeping up (+0.30 m): the model slightly over-predicts non-building areas.
3. **Cumulative vs Phase 1:** per-building MAE 3.28 → 2.48 m (−24%); 30 m+ MAE 10.0 → 6.0 m (−41%); 30 m+ bias −9.9 → −5.1 m. The tallest buildings are still the main weakness.
4. With a higher LR, validation is noisier early (epochs 1–3) but converges well. The model was likely under-trained at the Phase 1 LR.

**Decision:** C is the new best. Next: **D** (C + small MSE term) per plan. Then the **U-Net baseline** (gate G1) and a second seed of the winner.

## 2026-11-19 · Phase 2 run D: `p2d_dfc23_block` (offline run)

Config `p2/d_mse.yaml` = C + small MSE term (`w_mse: 0.05`). This is the **only** config difference from C. Took 56 min (some epochs ~115 s, probably other load on the PC); best checkpoint at epoch 27.

| DFC23 block test | MAE | RMSE | δ1 | bias | B-RMSE | B-bias | bld MAE | bld RMSE | floor ±1 | <10 m MAE / bias | 10–30 m MAE / bias | 30+ m MAE / bias |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | **1.90** | 5.14 | 0.50 | −0.40 | 7.18 | −1.06 | 2.79 | 4.50 | 0.84 | 2.06 / −0.81 | 3.24 / −1.77 | 7.23 / −6.92 |
| B | 2.06 | 5.32 | 0.53 | +0.17 | 7.10 | −0.28 | 2.65 | 4.22 | 0.85 | 2.11 / −0.41 | 2.94 / −1.27 | 6.32 / −5.63 |
| C | 2.03 | 5.25 | **0.56** | +0.30 | 6.92 | −0.01 | **2.48** | 4.04 | **0.87** | 2.03 / +0.05 | **2.69** / −0.90 | 5.97 / −5.11 |
| **D (C + MSE)** | 1.99 | **5.03** | 0.55 | +0.38 | **6.69** | +0.20 | **2.48** | **3.95** | **0.87** | 2.03 / −0.01 | 2.72 / **−0.77** | **5.52 / −4.64** |

Validation select score: best A 8.73 / B 8.65 / C 8.32 / **D 8.01**; last-5-epoch mean 8.95 / 8.71 / 8.57 / **8.13**. D's margin over C (~0.4) is ~3× the epoch-to-epoch noise, so the clearest step after A→B.

**Findings**
1. **D is the best overall model.**
   - Lowest RMSE (5.03), building RMSE (6.69) and per-building RMSE (3.95).
   - Best on the tallest buildings: 30 m+ MAE 5.97 → 5.52 m (−8%), bias −5.1 → −4.6 m.
   - Per-building MAE (2.48 m) and floor ±1 (87%) tie C.
   - As expected from an MSE term, it mainly reduces *large* errors (RMSE-type metrics), while MAE-type metrics stay level.
2. All-pixel MAE (1.99) is better than B/C, only A is lower (1.90).
3. **Watch item:** overall bias keeps rising (−0.40 → +0.17 → +0.30 → +0.38 m across A→D); non-building pixels are increasingly over-predicted. Check in the failure gallery (trees, edges) before tuning further.

**Phase 2 config sweep summary (DFC23 block, vs Phase 1):**
- Per-building MAE 3.28 → 2.48 m (−24%)
- Building RMSE 7.89 → 6.69 m (−15%)
- 30 m+ MAE 10.0 → 5.5 m (−45%), bias −9.9 → −4.6 m
- Floor ±1: 79 → 87%

**Decision:** D is the Phase 2 recipe. Remaining before gate G1:
1. U-Net baseline (same schedule)
2. Second seed of D (confirm)
3. D on DFC19 tile (comparison with published work) and DFC23 cross-city (New Delhi)

## 2026-11-19 · Phase 2 U-Net baseline: `p2u_dfc23_block` (offline run)

Config `p2/unet_baseline.yaml`: ResNet-34 U-Net with ImageNet init, on **A's recipe** (30 epochs, cosine, tall-aware selection, *no* height weighting or MSE). LRs are set for a CNN (encoder 1e-4, head 1e-3). Took 32 min (62 s/epoch, ~40% faster than DAv2-S); best checkpoint at epoch 28. **Model sizes are almost identical: U-Net 24.5 M vs DAv2-S 24.8 M parameters.**

| DFC23 block test | MAE | RMSE | δ1 | B-RMSE | B-bias | bld MAE | bld RMSE | floor ±1 | <10 m MAE | 10–30 m MAE / bias | 30+ m MAE / bias |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Train-mean baseline | 7.19 | 9.64 | 0.11 | 15.04 | – | 7.74 | – | 0.54 | – | – | – |
| **U-Net (A recipe)** | 2.37 | 5.88 | 0.40 | 8.38 | −1.75 | 3.48 | 5.44 | 0.78 | 2.45 | 4.11 / −2.35 | 9.43 / −9.11 |
| DAv2-S A (same recipe) | **1.90** | 5.14 | 0.50 | 7.18 | −1.06 | 2.79 | 4.50 | 0.84 | 2.06 | 3.24 / −1.77 | 7.23 / −6.92 |
| DAv2-S D (best) | 1.99 | **5.03** | **0.55** | **6.69** | +0.20 | **2.48** | **3.95** | **0.87** | **2.03** | **2.72 / −0.77** | **5.52 / −4.64** |

Validation select score: U-Net best 10.53 vs DAv2-S A 8.73 vs D 8.01.

**Findings**
1. **At the same model size and recipe, DAv2-S clearly beats the CNN:** per-building MAE −20% (3.48 → 2.79 m), building RMSE −14%, overall RMSE −13%, 30 m+ MAE −23%. The depth-foundation pretraining, not model size, accounts for the gain.
2. **The 30-epoch U-Net (3.48 m) is worse than a 5-epoch DAv2-S (3.28 m, Phase 1).**
3. The U-Net shares the same tall-building weakness, more strongly (30 m+ bias −9.1 m vs −6.9 m for DAv2-S A). The bias comes from the data and loss as well as the model, which is why the B–D loss changes matter.
4. The U-Net trains ~40% faster per epoch; its validation was still improving slightly at the end. A longer U-Net run would narrow the gap, but not close it.

**Gate G1 (DAv2 vs CNN): PASS on DFC23.** The other half of G1, checking the pipeline against the published DFC2019 U-Net (~2.98 m RMSE), still needs a U-Net run on the DFC2019 tile split.

## 2026-11-19 · U-Net on DFC2019 tile split: `p2u_dfc19_tile` (offline run): first diagnosis, SUPERSEDED

> **Superseded by the next entry.** The instability was not caused by the learning rate: it was a U-Net padding bug at evaluation time (fixed). The lower-LR rerun proposed below is not needed.

Same config as the DFC2023 U-Net (`p2/unet_baseline.yaml`: A recipe, encoder LR 1e-4, head LR 1e-3). Took 59 min (~112 s/epoch on 1024² DFC2019 tiles). **No second-seed run of D exists yet:** every run so far uses seed 0.

**Training was unstable.** Validation RMSE rose from 4.17 m (epoch 2) to 12.8 m (epoch 30) while training loss kept falling and validation per-building MAE stayed ~3 m. A diagnosis on 20 validation tiles found the epoch-30 model **hallucinates 140–155 m structures on ground and water** (true maxima 24–62 m). RMSE on ground pixels 3.1 → 13.7 m, on water 2.1 → 15.2 m; buildings 7.3 → 10.0 m. The tall-aware selection kept the **epoch-3 checkpoint** (select 13.21), so the test numbers come from the healthy early model.

| DFC19 tile test (150 images, 7,459 buildings) | MAE | RMSE | SI | <1 m | B-RMSE | bld MAE | floor ±1 | 10–30 m MAE / bias | 30+ m MAE / bias (n=17) |
|---|---|---|---|---|---|---|---|---|---|
| Train-mean baseline | 3.76 | 5.15 | 1.03 | 0.06 | 10.97 | 1.97 | 0.90 | – | – |
| U-Net (best = epoch 3) | 1.92 | 4.38 | 0.88 | 0.68 | 8.43 | 2.90 | 0.84 | **5.47** / −1.81 | 23.9 / −23.9 |
| DAv2-S Phase 1 (5 epochs, old recipe) | **1.26** | **3.38** | **0.68** | **0.74** | **7.69** | **2.06** | **0.93** | 7.97 / −7.70 | 25.6 / −25.6 |

**Findings**
1. **DAv2-S beats the U-Net on DFC2019 too**, even its 5-epoch Phase 1 version against the U-Net's best checkpoint: RMSE 3.38 vs 4.38 m, per-building MAE 2.06 vs 2.90 m. The U-Net is better only on 10–30 m buildings (5.5 vs 8.0 m MAE), where the old DAv2 recipe had a large bias that B–D since reduced.
2. **The pipeline check against the published U-Net (~2.98 m RMSE) is inconclusive.**
   - Our U-Net stopped improving after epoch 3, so it isn't a converged baseline.
   - The published figure probably comes from a random image split, which leaks (D13).
   - **Next step:** rerun the U-Net on DFC19 with ~3× lower LRs (stability), and optionally on the random split, to compare like with like.
3. The tall-aware checkpoint rule did its job: it protected the test result from a model that degraded late in training.
4. On DFC2019 with only 17 buildings above 30 m, the 30+ m bin is too small to compare models reliably.

**Gate G1:**
- DAv2 vs CNN: **pass on both datasets**.
- Pipeline vs published numbers: **pending** (stable U-Net rerun).

## 2026-11-19 · U-Net on DFC2019: `p2u_dfc19_tile` + U-Net padding bug

Config `p2/unet_baseline.yaml` on the DFC2019 tile split (30 epochs, 112 s/epoch, 58 min).

**What looked wrong:** validation RMSE rose from 4.2 m (epoch 2) to 12.8 m (epoch 30) while training loss kept falling, so best-checkpoint selection kept epoch 3. About 2% of pixels had errors > 20 m, with predictions up to 165–172 m where the true maximum was 23–60 m; a third of them were in the bottom rows of each tile.

**Cause: an inference bug in the U-Net, not the model.** `UNetHeight` reflect-padded only bottom/right up to a multiple of 32. In training (518 px crops) that is 26 px; at evaluation (full 1022 px DFC2019 tiles) it is 2 px. The model's border behaviour broke on the thin one-sided pad and got worse as training went on. DAv2 doesn't pad and is unaffected. DFC23 is evaluated at 518 px (same padding as in training), so it was barely affected.

**Fix:** symmetric reflect padding with a 32 px margin on every side (`pad_amounts()`, tested). Same checkpoint, validation: RMSE 12.84 → **3.55 m**, max prediction 172 → 66 m. New `scripts/evaluate_run.py` re-scores saved checkpoints after a fix (writes `*_reeval.json`, keeps the originals).

**Re-evaluated test results (150 tiles, fixed code)**

| Model | Dataset | RMSE | MAE | B-RMSE | bld MAE | floor ±1 |
|---|---|---|---|---|---|---|
| U-Net, last epoch (30) | DFC19 tile | 3.52 | 1.30 | 8.03 | 1.89 | 0.94 |
| U-Net, "best" (epoch 3, chosen under the bug) | DFC19 tile | 4.13 | 1.73 | 8.39 | 2.69 | 0.88 |
| DAv2-S Phase 1 (5 ep, old recipe) | DFC19 tile | **3.38** | **1.26** | **7.69** | 2.06 | 0.93 |
| U-Net best / last | DFC23 block | 5.94 / 5.96 | 2.38 / 2.39 | 8.50 / 8.66 | 3.48 / 3.48 | 0.78 |

**Findings**
1. **Pipeline check (gate G1, part 2): PASS.** Our U-Net reaches 3.52 m RMSE on the leak-free DFC2019 tile split. That's in the expected range of the published ~2.98 m, which was probably measured on an easier, leaky random split.
2. **DAv2-S still wins on DFC2019:** even the 5-epoch Phase 1 recipe beats a 30-epoch U-Net on RMSE (3.38 vs 3.52) and building RMSE (7.69 vs 8.03). The U-Net's slightly better per-building MAE (1.89 vs 2.06) comes from DFC2019's many low houses (see Phase 0 note: never quote a single per-building number for DFC2019).
3. **DFC23 U-Net results are unchanged by the fix** (3.48 m per-building), so the 19 Nov DAv2-vs-U-Net conclusion stands.
4. The DFC2019 U-Net's checkpoint selection was corrupted by the bug; its number comes from the last epoch. A re-run with the fixed code (~1 h) would give properly selected numbers. Optional, since the conclusion is clear.

**Gate G1: PASS** (DAv2 beats the CNN on both datasets; pipeline matches the published range). Remaining before closing Phase 2: config D second seed, D with New Delhi held out, D on DFC2019 tile.

## 2026-11-20 · Config D, second seed: `p2d_dfc23_block_s1` (offline run)

Same config as `p2d_dfc23_block` with `--seed 1` (training seed only; validation and test samples are fixed). 30 epochs, ~106 s/epoch, 54 min.

| DFC23 block test (150 tiles, 9,284 buildings) | seed 0 | seed 1 | spread |
|---|---|---|---|
| per-building MAE | 2.48 | 2.51 | 0.03 |
| building-pixel RMSE | 6.69 | 6.75 | 0.06 |
| all-pixel RMSE | 5.03 | 4.98 | 0.05 |
| floor ±1 | 0.866 | 0.863 | 0.003 |
| MAE <10 / 10–30 / 30+ m | 2.03 / 2.72 / 5.52 | 1.97 / 2.85 / 5.78 | – |
| bias 10–30 / 30+ m | −0.77 / −4.64 | −1.24 / −5.14 | – |
| overall pixel bias | +0.38 | +0.17 | – |
| best epoch (val select) | 27 (8.01) | 27 (8.19) | – |

**Findings**
1. **Seed noise ≈ 0.03 m per-building MAE** (two seeds, rough). The A→B (0.14) and B→C (0.17) gains are real; C vs D (2.48 vs 2.48) is a tie overall, and D is kept for its tall-building and building-RMSE gains.
2. **Tall-building under-prediction is systematic** (30 m+ bias −4.6 / −5.1 m with both seeds) → Phase 3 failure gallery; candidate v1.1 fixes: higher `w_tall`, height-range calibration.
3. **The "rising overall bias" was mostly seed noise** (+0.38 vs +0.17 m): dropped as a concern.
4. Both seeds plateau from epoch ~21 and select epoch 27: 30 epochs is enough.
5. Report D on DFC23 block as **per-building MAE 2.50 ± 0.02 m, building RMSE 6.72 m, floor ±1 86.5%** (mean of 2 seeds).

## 2026-11-20 · Config D on New Delhi held out and on DFC2019: `p2d_dfc23_cross_city`, `p2d_dfc19_tile` (offline run)

Both seed 0, 30 epochs, code at 62d1d02. Cross-city: ~120 s/epoch, 61 min; validation comes from the training cities. DFC19 tile: ~190 s/epoch, 95 min.

**DFC23 cross-city (New Delhi unseen; 131 tiles, 5,010 buildings)**

| Model | RMSE | B-RMSE | B bias | bld MAE | floor ±1 | <10 m MAE / bias | 10–30 m MAE / bias | 30+ m MAE / bias (n=198) |
|---|---|---|---|---|---|---|---|---|
| Phase 1 (5 ep) | 5.38 | 10.02 | – | 6.15 | 0.48 | – | – / −6.96 | – / −19.4 |
| **Config D (30 ep)** | 5.09 | 9.47 | −6.38 | **5.76** | 0.50 | 2.42 / −0.11 | 6.60 / −6.54 | 17.3 / −17.3 |

**DFC2019 tile split (150 tiles, 7,459 buildings)**

| Model | MAE | RMSE | B-RMSE | bld MAE | floor ±1 | 10–30 m MAE / bias (n=318) | 30+ m MAE / bias (n=17) |
|---|---|---|---|---|---|---|---|
| U-Net, last epoch (fixed padding) | 1.30 | 3.52 | 8.03 | 1.89 | 0.94 | – | – |
| DAv2-S Phase 1 (5 ep) | 1.26 | 3.38 | 7.69 | 2.06 | 0.93 | 7.97 / −7.70 | 25.6 / −25.6 |
| **DAv2-S config D (30 ep)** | **1.21** | **3.18** | **7.12** | **1.62** | **0.95** | 5.79 / −5.31 | 20.0 / −20.0 |

**Findings**
1. **DFC2019: config D is the best model on every metric**, now including per-building MAE (1.62 vs U-Net 1.89). RMSE 3.18 m on the leak-free tile split is close to the published ~2.98 m (probably a leaky random split). The DFC23-tuned recipe transfers to a different sensor and region without changes.
2. **New Delhi: the recipe helps only a little out of domain.** Per-building MAE 6.15 → 5.76 m (−6%), against −24% in-domain (3.28 → 2.48 m). The generalisation gap is now the biggest weakness: 5.76 vs 2.50 m in-domain.
3. **The New Delhi error is almost all under-prediction of mid- and high-rise buildings.** Low buildings are fine (2.4 m MAE, bias −0.1 m). In the 10–30 m bin, MAE 6.60 against bias −6.54 means nearly every building is predicted about 2 floors too low; every 30 m+ building is under-predicted (bias = −MAE = −17.3 m). New Delhi is also 66% 10–30 m buildings, against 45% in the block test set.
4. Validation (training cities) does not see this gap (val select 10.2, smooth curve). City-level held-out testing is needed to report generalisation honestly (S3).
5. DFC2019 validation was noisier (select 9.8–12.8 through training); the tall-aware rule picked epoch 16. With only 17 buildings above 30 m, the DFC2019 tall-building bin stays too small to rank models.

**Phase 2: complete.** Recipe = config D. Headline numbers: DFC23 block 2.50 ± 0.02 m per-building MAE (2 seeds); DFC19 tile RMSE 3.18 m; New Delhi unseen 5.76 m.

Carried into Phase 3:
- New Delhi failure analysis: is the under-prediction a global scale offset (fixable by per-city linear calibration) or appearance-dependent? Check by fitting a single scale factor on a few New Delhi tiles and re-scoring the rest.
- Tall-building under-prediction on all datasets (failure gallery; v1.1 fixes).
- Controlled leakage study (D13), JAX→OMA, viewer polish, gate G2.

## 2026-11-20 · Phase 3 started: is the New Delhi gap one scale factor? (`scripts/calibration_check.py`)

Method: per-building medians from config D's best checkpoint on each test tile, then (1) ref/pred ratio by height bin, (2) best scale per tile, (3) few-shot calibration: fit one factor on K random New Delhi tiles (scale through the origin, L1; or affine, least squares), score the other tiles, 50 repeats. Control: the same on the block run (seen cities). Outputs: `<run>/calibration_best.json`, `<run>/buildings_best.npz`.

| Per-building, held-out tiles | MAE | 10–30 m MAE | 30+ m MAE | floor ±1 | fitted scale |
|---|---|---|---|---|---|
| New Delhi, no calibration | 5.77 | 6.60 | 17.3 | 0.50 | – |
| New Delhi, scale from 1 tile | 4.91 | 4.72 | 9.9 | 0.59 | 1.53 ± 0.33 |
| New Delhi, scale from 3 tiles | 4.48 | 4.14 | 9.1 | 0.63 | 1.54 ± 0.20 |
| **New Delhi, scale from 5 tiles** | **4.24** | **3.88** | **9.5** | **0.66** | **1.48 ± 0.09** |
| New Delhi, scale from 10 tiles | 4.23 | 3.89 | 9.5 | 0.66 | 1.48 ± 0.09 |
| New Delhi, oracle scale (all tiles) | 4.16 | – | – | – | 1.47 |
| Seen cities (control), oracle scale | 2.48 → 2.48 | – | – | – | 1.00 |

**Findings**
1. **Most of the New Delhi gap is a single scale error: the model predicts buildings about 1.47× too low.** Five labelled tiles are enough to estimate it (1.48 ± 0.09) and cut per-building MAE by 26% (5.77 → 4.24 m), the 10–30 m error by 41% and the 30 m+ error by 45%; floor ±1 rises from 50% to 66%. More tiles add nothing.
2. **It is specific to the unseen city.** On seen cities the fitted scale is 1.00 and calibration doesn't help (2.48 → 2.50 m with 5 tiles), so this is a domain shift, not a general bias of the model.
3. **A scale is the right correction; affine is not better** (4.29 vs 4.24 m with 5 tiles, and much worse with 1 tile). By predicted height the ratio is roughly flat (1.4–1.7). By reference height it rises from 0.85 to 2.0, which partly reflects regression to the mean and partly that the tallest buildings are compressed further.
4. **What scale can't fix:** after calibration New Delhi is still 4.24 vs 2.48 m in-domain. Per-tile scales vary (p10–p90: 1.25–1.94) and 30 m+ buildings keep a 9.5 m error. The rest is appearance-dependent and needs New Delhi-like training data (v1.1: synthetic data, or a small fine-tune).
5. The 15 Gaofen-2 tiles (91 buildings) are much worse (MAE 12.1 m, bias −11.9 m) than the 116 SuperView-1 tiles (5.6 m): the model has seen only 47 Gaofen-2 tiles, all from Brasília.

**Product angle:** "label 5 tiles of a new city → 26% lower error" is a cheap, practical deployment step. It goes into the README as a documented option, kept separate from the uncalibrated zero-shot number.

Next in Phase 3: failure gallery (tall buildings, Gaofen-2, per-tile scale outliers), controlled leakage study protocol (D13), JAX→OMA, viewer polish, gate G2.

## 2026-11-20 · Phase 3: failure gallery (`scripts/failure_gallery.py`, `scripts/shift_check.py`)

Config D best checkpoints, each run's own test sample. Pictures (RGB | reference | prediction | error) for the worst tiles per failure type are in `S:/sat2city-data/gallery/<run>/` (local only: DFC23 imagery licence unverified).

**Pixel error by surface (DFC2019 tile split, 150 tiles)**

| Surface | MAE | RMSE | bias |
|---|---|---|---|
| ground | 0.50 | 1.54 | +0.21 |
| water | 0.17 | 0.67 | −0.05 |
| trees | 3.24 | 4.57 | **−1.54** |
| building | 3.71 | 7.12 | −1.73 |
| bridge / elevated road | 6.64 | 8.48 | **−6.27** |
| building edges (3 px rim) / interiors | 2.57 / 4.09 | 4.75 / 7.74 | −0.82 / −2.04 |

**DFC2023:** block test building edges +0.78 m bias vs interiors +0.01 m (edges blur outward); New Delhi edges −5.8 / interiors −6.6 m (the whole building is low, not just its edges). Building pixels by sensor, New Delhi: Gaofen-2 MAE 9.9 m vs SuperView-1 7.2 m.

**Per building by height and footprint size (DFC23 block):** within each height bin the error barely depends on footprint size (30 m+: small 5.1, mid 6.0, large 5.1 m MAE). On DFC2019 the 10–30 m buildings with small footprints (< 100 m², at the corrected 0.3 m GSD) are worst (MAE 9.0 m, bias −8.7 m, n=108), mostly thin parts of larger structures.

**Findings**
1. **Trees are under-predicted (−1.5 m), not over-predicted.** The earlier worry about trees inflating the bias is not supported.
2. **Bridges and elevated roads are the worst surface** (−6.3 m bias): the model reads them as ground. They aren't buildings, so LoD1 output is unaffected, but flood/shadow views would be.
3. **Tall-building misses have two causes:**
   - **Compression:** buildings over 60 m come out at about 40% of their height on DFC23 (median pred/ref 0.40; 0.92 for 30–60 m). The model rarely predicts above ~40 m.
   - ~~Off-nadir lean on DFC2019 downtown tiles~~ **Corrected by the audit below:** the DFC2019 reference *is* registered to each view (height contours follow the roofs in the image). The red/blue pairs on JAX_164 are neighbouring buildings of different heights blended together, plus a reference artefact (a jagged 25 m+ streak across the convention-centre roof). Consistent with this, whole-tile shifts remove only 1% of building error on DFC2019 (7% on DFC23 block, mostly Berlin).
4. **No hallucinated towers.** The largest over-predictions are blended neighbours and reference artefacts (a crane-like diagonal structure in JAX_164), not invented buildings.
5. **Some "tall misses" are footprint fragments** (1–40 px instances at tile edges with a tall reference median). They are few, but they inflate the 30 m+ error on small bins.
6. **New Delhi:** dense 8–12-storey apartment blocks are predicted at about half height; the shape is right, the scale is wrong (consistent with the 1.47 calibration factor). A Gaofen-2 construction site is predicted as ~15 m tall.

## 2026-11-20 · Phase 3: leakage study set up, viewer polish

**Leakage study (D17):** splits `dfc19_leak_a/b` (14 test tiles, 205 shared test views, 200 swapped training views). Model A is already scored on the shared test views (`p2d_dfc19_tile`, re-evaluated): **RMSE 3.19 m, MAE 1.22, building RMSE 7.16, per-building MAE 1.61, floor ±1 95.1%**. Model B needs one run (`configs/train/p3/README.md`).

**Viewer:**
- Tile picker grouped by city and split (`GET /benchmark/{dataset}/tiles`), plus a Random button.
- Height legend and flood legend.
- Per-dataset checkpoints in the API (`SAT2CITY_CKPT_DFC19`, `SAT2CITY_CKPT_DFC23`).
- **Static DFC2019 demo** (`web/demo/`, made by `scripts/export_demo.py` with `p2d_dfc19_tile`): 3 unseen test tiles (Jacksonville downtown, Jacksonville mixed, Omaha), daylight sun, CC-BY attribution shown. Opens with no API: ready for GitHub Pages.
- Buildings now cast shadows but don't receive them (receiving caused stripe artefacts on roofs); the camera frames the whole tile.

Tests: 47 pass (new: tile picker, per-dataset checkpoint).

**Remaining in Phase 3:** two training runs (leakage model B, Jacksonville → Omaha), then gate G2.

## 2026-11-20 · Project audit before the Phase 3 runs

Full review of code, data assumptions and decisions. Checks were run on data, not assumed.

**Errors found and fixed**
1. **DFC2019 pixel size was wrong: ~0.3 m, not 1.3 m.** The files carry no pixel size; measured on the imagery (cars ~15 px long, parking bays ~8 px wide). 1.3 m is the WorldView-3 MSI band resolution, mixed up in the Phase 0 research note. **Heights and all accuracy metrics are unaffected** (per-pixel, vertical). Affected: 3D placement of DFC19 tiles (buildings drawn ~4.3x too wide for their height), `area_m2` (~19x too large), the failure gallery's DFC19 size table and the shift check's metres. Fixed in one constant (`sat2city.data.dfc19.GSD = 0.3`) used by the API, `infer.py`, `export_demo.py`, `shift_check.py` and `failure_gallery.py`; demo re-exported; DATA and RESEARCH notes corrected.
2. **The DFC2023 block split has spatial overlap between train and test.** Tiles are 256 m wide but their centres are ~120 m apart, and blocks were assigned by tile centre. 112 of 282 test tiles (40%) and 111 of 277 val tiles overlap a training tile (93 test tiles by > 25%; mean 15% of test pixels). The cross-city (New Delhi) test has **zero** overlap. **Effect measured:** overlapping tiles are *not* easier (per-building MAE 2.58 vs 2.42 m on clean tiles), and re-scoring on the 170 clean test tiles (`dfc23_block_clean`) leaves every conclusion unchanged:

| Run | per-building MAE (original 150 / clean 170 tiles) | building RMSE (clean) | floor ±1 (clean) |
|---|---|---|---|
| D seed 0 | 2.48 / **2.45** | 5.59 | 0.867 |
| D seed 1 | 2.51 / **2.49** | 5.58 | 0.862 |
| C | 2.48 / 2.44 | 5.75 | 0.866 |
| U-Net | 3.48 / 3.47 | 7.09 | 0.769 |
| Phase 1 DAv2-S | 3.28 / 3.13 | 6.44 | 0.797 |

   **Decision:** `dfc23_block_clean` (170 test tiles, no train overlap) is the reported DFC23 benchmark from now on: **D = 2.47 ± 0.02 m per-building MAE** (2 seeds). Validation still overlaps training (it only selects checkpoints); not worth re-running.
3. **My failure-gallery explanation of the DFC2019 red/blue pairs (off-nadir lean) was wrong** (see the corrected entry above): the reference follows the roofs in each view.

**Checked and found sound**
- Recipe selection A→D used **validation**, not test. Seeds: Python/NumPy/torch seeded; DataLoader workers get distinct seeds.
- Evaluation and viewer use the same inference path for benchmark tiles (one window at native size). DFC23 512 px tiles are resized to 518 in both training and evaluation (consistent, +1.2%).
- Both DFC23 sensors are uint8 RGB, so no per-image normalisation differs between SuperView-1 and Gaofen-2.
- Losses, tall weights, LR schedule, checkpoint/resume and metrics (delta only where ref ≥ 1 m; per-building excludes footprints with ref median < 2 m, D10) behave as documented.
- New Delhi calibration survives a stricter test: excluding every evaluation tile that overlaps a fitting tile (all 131 New Delhi tiles overlap a neighbour) gives 4.23 m with 5 tiles (was 4.24).

**Logic and goal issues to act on (not code bugs)**
1. **Published comparison was framed against the wrong number.** S1's reference is Depth2Elevation on DFC2019: direct DAM fine-tune 2.60 m, D2E 2.45 m RMSE (ViT-B, test at 1022 px, probably a random split). We quoted the U-Net's ~2.98 m. Report 3.18 m (DAv2-S, leak-free tile split) against 2.60 / 2.45 m, and let the leakage study show how much of the gap is the split.
2. **The leakage study has one seed per model.** DFC19 seed noise is unknown (DFC23: ~0.03 m per-building MAE). Rule fixed before the run: if |B − A| in building RMSE < 0.15 m, call it inconclusive and run a second seed of B.
3. **S3 "cross-dataset" (DFC19 ↔ DFC23) is in the success criteria but not in the Phase 3 task list.** No training needed: score each model on the other dataset, resampling images to the training GSD (0.3 vs 0.5 m).
4. **Uploads (`POST /predict`) don't resample to the model's training resolution.** `gsd` only places the result on the globe. Monocular height depends on image scale (New Delhi lesson), so arbitrary imagery needs resampling to 0.5 m before prediction (Phase 4 API work). Documented in the endpoint for now.
5. **"One satellite image → 3D city" depends on reference footprints.** Benchmark tiles use annotated footprints; uploads use height-threshold blobs, which are poor. The v1.0 README must say so; a footprint model is the v2.0 building-mask head.
6. **Licence scope:** besides DFC2023 imagery, the *weights* of every DFC2023-trained model come from data with unchecked terms. Until the licence is checked, the public demo and HF Space should use the DFC2019 model (CC-BY data).
7. **Calibration claim wording:** "5 labelled tiles" means 5 tiles with *height* references (e.g. a stereo or LiDAR patch, or surveyed floor counts), not just footprints.
8. DFC2019 tiles carry no coordinates, so whether neighbouring DFC2019 tiles overlap can't be checked. Caveat for the tile split.

## 2026-12-21 · Phase 3: cross-dataset transfer DFC2019 ↔ DFC2023 (S3, no training)

`scripts/cross_dataset_check.py RUN` scores a config-D model on the *other* dataset's test sample, once on the image as it is and once resampled to the training pixel size (DFC19 0.3 m, DFC23 0.5 m; new `scale` option in `predict_tile`). Targets: DFC2019 tile test (150 views, 7,459 buildings), DFC2023 `block_clean` test (170 tiles, 10,406 buildings). Per-building MAE / bias in m.

| Model → test set | RMSE | B-RMSE | bld MAE | <10 m | 10–30 m | 30 m+ |
|---|---|---|---|---|---|---|
| DFC19 model on DFC19 (in-domain) | 3.18 | 7.12 | 1.62 | 1.39 / −0.15 | 5.79 / −5.31 | 20.0 / −20.0 (n 17) |
| DFC23 model on DFC19, native | 4.56 | 7.31 | 2.40 | 2.24 / −0.40 | 5.32 / −0.46 | 15.1 / −13.0 |
| DFC23 model on DFC19, resampled ×0.6 | 4.70 | **6.96** | 2.42 | 2.26 / −0.56 | 5.48 / −2.63 | 12.8 / −11.5 |
| DFC23 model on DFC23 (in-domain) | 4.52 | 5.59 | 2.45 | 2.13 / −0.17 | 2.63 / −0.73 | 3.77 / −3.20 |
| DFC19 model on DFC23, native | 7.69 | 11.04 | 6.74 | 2.84 / −1.44 | 8.98 / −8.79 | 22.3 / −22.3 |
| DFC19 model on DFC23, resampled ×1.67 | 8.17 | 11.63 | 7.36 | 3.29 / −1.75 | 9.69 / −9.49 | 23.9 / −23.9 |

**Findings**
1. **Transfer is one-way.** DFC23 → DFC19 works: building RMSE matches the in-domain DFC19 model (7.31 / 6.96 vs 7.12 m). Low houses are worse (2.24 vs 1.39 m), but mid-rise buildings are *better* (10–30 m bias −0.5 vs −5.3 m) and so are the few towers. DFC19 → DFC23 fails: per-building MAE 6.7 m against 2.45 m in-domain, close to the DFC23 train-mean baseline (7.74 m on the original sample).
2. **Likely cause: the height range seen in training.** Pixel size alone doesn't explain it. 95% of DFC2019 test buildings are under 10 m and there are only 17 over 30 m. On DFC23 the DFC19 model predicts 10–30 m buildings 9 m too low and 30 m+ towers 22 m too low. Resampling to the training GSD makes it slightly worse. Sensor, viewing angle and city style change along with the height range, so this test can't separate them.
3. **Resampling is not a clear win either way.** It slightly improves building RMSE for DFC23 → DFC19 (7.31 → 6.96) and slightly hurts the other numbers. Each pair also changes sensor (WorldView-3 vs SuperView-1/Gaofen-2), which a GSD resize doesn't touch. So the Phase 4 upload resampling (audit item 4) stays sensible as a default, but it won't fix unfamiliar imagery by itself.
4. **Implication for the DFC19 model's tall-building error** (10–30 m bias −5.3 m in-domain): the DFC23-trained model has almost none on the same buildings (−0.5 m), which points to too few tall examples in DFC19. Joint DFC19 + DFC23 training is the obvious v1.1 experiment. The licence caveat applies: weights trained on DFC23 can't be published until its terms are checked.

**Compared with the paper:** Depth2Elevation reports GAMUS → DFC19 at 2.62 m RMSE (ViT-B, different source dataset and probably different test split, so only a rough reference). Our DFC23 → DFC19 is 4.56 m RMSE with DAv2-S, against 3.18 m in-domain.

The scripts now share one `load_run` helper (`sat2city.infer`) instead of each loading the checkpoint itself.

**Remaining in Phase 3:** leakage model B (`p3_leak_b`) and Jacksonville → Omaha (`p3_dfc19_jax2oma`) runs, then gate G2.

## 2026-12-30 · Phase 3: leakage study, Jacksonville → Omaha, gate G2

**Leakage (`p3_leak_b` vs `p2d_dfc19_tile`, same 205 test views, 10,412 buildings)**

| | RMSE | B-RMSE | bld MAE | floor ±1 | 10–30 m MAE | 30 m+ MAE (n 21) |
|---|---|---|---|---|---|---|
| A, locations unseen | 3.19 | 7.16 | 1.61 | 0.951 | 5.59 | 18.6 |
| B, 200 other views of them in training | 2.88 | 6.51 | 1.42 | 0.957 | 5.19 | 17.0 |

- Gap in B-RMSE: −0.65 m (−9%), above the 0.15 m threshold set in the audit, so it counts as a real effect. Bootstrap over locations: 95% interval −0.91 to −0.27 m. B is better at 13 of 13 locations with buildings (OMA_144 has none).
- JAX_164 (downtown) dominates the absolute error: 14.5 → 13.3 m.
- On the validation tiles, which neither model saw, B's best selection score is 2% better (9.59 vs 9.78), against 9% on the test locations. So most of the gain looks specific to the test locations, but a small part may be B simply being a slightly better run.
- One seed per model. The interval covers locations, not training noise.
- Leakage doesn't show that the published 2.45 / 2.60 m come from a leaky split. The paper doesn't say how it split, and its encoder is larger.

**Jacksonville → Omaha.** The run's own test sample (150 views of all Omaha tiles) gives RMSE 4.17, B-RMSE 8.99, bld MAE 1.94, but includes tiles the two-city model trained on. Like for like on the 261 Omaha views of the tile test (`tile_oma`):

| Trained on | RMSE | B-RMSE | bld MAE | bias | floor ±1 |
|---|---|---|---|---|---|
| JAX + OMA (1,997 views) | 1.90 | 2.50 | 1.19 | −0.17 | 0.981 |
| JAX only (851 views) | 2.33 | 3.04 | 1.61 | −0.75 | 0.960 |

A moderate drop (+36% per-building MAE), mixed with a smaller training set. No building over 30 m in these tiles. On the wider Omaha sample the 19 towers are missed badly (30 m+ bias −36.6 m).

**Gate G2: are per-building heights trustworthy? Pass, with limits.** No numeric threshold was fixed beforehand, so this is a judgement.
- The fallback (height-field mesh) was meant for misaligned roofs and footprints. The shift check removes only 1% of building error on DFC19 and 7% on DFC23, so block models stay.
- Good enough for buildings under 30 m in cities like the training data: 86% within one floor on DFC23.
- Not good enough for towers in DFC19, or for unfamiliar cities without calibration (New Delhi 5.8 m, 4.2 m after scaling).

**Phase 3 experiments are done.** Next is Phase 4: ONNX export, upload resampling, hosted demo.

## 2026-12-31 · Demo online, building count fixed

The demo is live at https://sreedasa.github.io/Sat2City/. Checking it showed 177 buildings on a tile with about 15 visible.

- **Cause:** building labels are 8-connected, but `rasterio.features.shapes` traces 4-connected regions, so a building with corner-only joins was exported as several polygons and each was counted. The median height and flood counts in the panel were off for the same reason.
- **Fix:** one feature per building (`building_shapes` in `geo/lod1.py`, also used by the API and `infer.py`), and the viewer counts by building id. The benchmark metrics work on the labels, so they are unaffected.
- **Demo only:** footprints under 10 m² are left out as scraps of the reference mask. Counts are now 16, 25 and 68 (were 177, 81 and 113).
- On narrow screens the panel starts folded and the camera steps back to show the whole tile.

## 2026-12-31 · Phase 4: ONNX export, resampling, second seeds (overnight)

**ONNX (S6).** Median model-call time in ms, quiet laptop; the image copy in and heights copy out are included.

| | GPU 518 | GPU 1022 | CPU 518 | CPU 1022 |
|---|---|---|---|---|
| PyTorch (bf16 on GPU) | 25 | 129 | 407 | 2829 |
| FP32, default export | 79 | 3435 | – | – |
| FP32, plain attention | 67 | 3272 | 475 | 5353 |
| FP32, fused attention | 62 | 462 | 322 | 2254 |
| FP16, default export | 51 | 415 | – | – |
| FP16, plain attention | 44 | 322 | – | – |
| FP16, fused attention | 29 | **126** | – | – |
| INT8, plain attention | – | – | 383 | 4885 |
| INT8, fused attention | – | – | **256** | **1927** |

- The default export adds an always-true mask and a NaN check to every attention layer. At 1022 px each attention map is 5,330 x 5,330 per head, so FP32 most likely spilled out of the 4 GB of GPU memory.
- Accuracy on the full test sets (B-RMSE, DFC23 / DFC19): PyTorch 5.593 / 7.120, FP32 5.587 / 7.117, FP16 5.588 / 7.118, INT8 5.639 / 7.209. Gate G3 passes.

**Resampling (audit item 4).** 80 DFC23 test tiles resized to pretend other pixel sizes. Without resizing back, per-building MAE is 5.14 m at 1.0 m pixels and 12.57 m at 1.5 m; with it, 2.53 and 2.78 m (2.47 m at the native 0.5 m). On by default in `infer.py` and `POST /predict`. The earlier DFC19 <-> DFC23 test showed no gain because the sensor and cities changed too.

**Bug fixed.** `predict_large` crashed on images longer than one window but narrower than it (e.g. 500 x 1500 px): the window start went negative.

**Leakage study, three seeds.** B-RMSE on the shared 205 views:

| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| A, locations unseen | 7.16 | 7.45 | 7.63 | 7.41 |
| B, other views in training | 6.51 | 6.22 | 5.83 | 6.19 |
| gap (95% interval over locations) | 0.65 (0.27–0.91) | 1.23 (0.41–1.82) | 1.80 (0.48–2.74) | 1.23 |

Per-building MAE: A 1.61 / 1.60 / 1.74, B 1.42 / 1.43 / 1.44. The direction is the same every time and the A and B ranges don't overlap. The size isn't pinned down: the gap varies almost threefold between seeds. Downtown JAX_164 carries most of it (15.5 vs 11.7 m in seed 2), but B is also better at all 13 locations in seeds 0 and 2, and at 11 in seed 1 (the other two are ties).

**DFC19 headline.** Seed 0 was the best of the three on the tile test (B-RMSE 7.12 / 7.35 / 7.50), so the README now gives the mean: RMSE 3.26, B-RMSE 7.32, per-building MAE 1.64.

**Jacksonville -> Omaha, size control (`p3_dfc19_tile_small`).** Both cities, 852 views from 36 locations. On the 261 Omaha test views: B-RMSE 2.88, bld MAE 1.59, against 3.04 / 1.61 for Jacksonville only (851 views) and 2.50 / 1.19 with all 1,997 views (2.71 / 1.23 for seed 1). **This changes the 30 Dec reading:** nearly all of the per-building drop comes from having less data, not from the unseen city. One seed each. Omaha and Jacksonville are both low-rise US cities, so this says nothing about New Delhi.

## 2026-12-31 · Upload demo that runs in the browser

Hugging Face now asks for a paid plan to create Docker or Gradio Spaces on a CPU, so the hosted API is replaced by a page that runs the ONNX model on the visitor's own device (D20). Built and tested locally, not published yet.

- **Speed**, 1024 x 1024 px tile (9 windows of 518 px) in the desktop app's browser on my laptop: about 5 s with WebGPU (FP16), 29 s on one CPU thread (INT8). Not tried on a phone, Firefox or Safari.
- **Same answer as Python:** given the same height map, the JavaScript footprint code returns the same 36 buildings with identical heights and areas. End to end on JAX_164_008, the browser finds 34 (GPU) or 37 (CPU) buildings, Python 36.
- **Checked by hand:** PNG, JPEG, 16-bit UTM GeoTIFF, 0.5 m pixels, a strip narrower than a window, an oversized image (cropped to the middle 460 m), an image with no buildings, broken files, a missing pixel size.
- **Known weakness:** footprints come from thresholding the height map, so close buildings merge into one block and trees can count as buildings.

**Smaller windows look better on DFC19.** All 150 tile-test views, `p2d_dfc19_tile`, FP16:

| | RMSE | B-RMSE | bld MAE | bld bias |
|---|---|---|---|---|
| whole tile at 1022 px (as reported so far) | 3.18 | 7.12 | 1.62 | -0.43 |
| overlapping 518 px windows | 2.86 | 5.81 | 1.49 | 0.04 |

518 px is the training crop size, which may be why. One seed, and measured on the test set, so the headline numbers stay as they are until validation views and the other two seeds agree.

## 2026-12-31 · 518 px windows confirmed on DFC19 (three seeds)

Follow-up to the one-seed result above, `scripts/window_check.py`. Building-pixel RMSE:

| | val 518 | val 770 | val 1022 | test 518 | test 1022 |
|---|---|---|---|---|---|
| config D, seed 0 | 4.48 | 4.38 | 4.80 | 5.82 | 7.12 |
| config D, seed 1 | 4.29 | 4.34 | 4.97 | 5.74 | 7.35 |
| config D, seed 2 | 4.57 | 4.50 | 4.80 | 6.25 | 7.50 |
| **config D, mean** | 4.44 | 4.41 | 4.86 | **5.94** | **7.32** |
| U-Net (last checkpoint) | 5.90 | 5.87 | 5.91 | 8.09 | 8.03 |

- **Choice of size:** 518 and 770 are tied on validation. 518 has the lower RMSE (2.97 vs 3.00) and per-building MAE (1.46 vs 1.48), is the training crop size and is what the ONNX export uses. I had already seen the seed 0 test result for 518, so the choice wasn't fully blind; seeds 1 and 2 were.
- **Test, mean of three seeds:** RMSE 3.26 -> 2.91, per-building MAE 1.64 -> 1.48. Buildings over 30 m (17 of them): MAE 21.5 -> 11.6 m.
- **Not everywhere:** better at 9, 11 and 9 of 13 test locations, and most of the gain is downtown Jacksonville (JAX_122, JAX_164). OMA_278 (validation) is worse in all three seeds, OMA_181 much worse in seed 1.
- **Why:** not tested. The U-Net doesn't change, so it isn't just averaging of overlaps; the transformer probably does worse at image sizes it wasn't trained on.
- The leakage, Omaha, cross-dataset and ONNX tables still use whole tiles. Checkpoints were also chosen on whole validation tiles.
