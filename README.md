# Sat2City3D

**3D buildings from a single satellite image.**

[![tests](https://github.com/SreedasA/Sat2City/actions/workflows/tests.yml/badge.svg)](https://github.com/SreedasA/Sat2City/actions/workflows/tests.yml)
[![live demo](https://img.shields.io/badge/demo-live-f0b35a)](https://sreedasa.github.io/Sat2City/)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[![Satellite image, predicted height map and 3D buildings for a tile in Jacksonville](docs/media/pipeline.jpg)](https://sreedasa.github.io/Sat2City/)

*A test tile in Jacksonville, Florida. The model never saw this place in training.*

### [▶ Open the 3D demo](https://sreedasa.github.io/Sat2City/)

**[Try it on your own image](https://huggingface.co/spaces/Sreedas/Sat2City3D)** on Hugging Face

City height maps usually need LiDAR or pairs of images. I wanted to see how far one ordinary image can go. I fine-tuned Depth Anything V2-Small to predict height in metres, then turned the result into 3D buildings you can explore in the browser, with sliders for sun and water level.

## Results

Average height error per building, on places the model never saw:

| Dataset | U-Net baseline | My model | Buildings tested |
|---|---|---|---|
| DFC2023, 11 cities | 3.47 m | **2.47 m** | 10,406 |
| DFC2019, Jacksonville and Omaha | 1.89 m | **1.48 m** | 7,459\* |

\* Counts a building again for each image it appears in.

On DFC2023, 86% of buildings are within one floor of their true height. A 300 m tile takes about 0.25 s on a laptop RTX 3050.

[All results and experiments →](docs/RESULTS.md)

## What I learned

- **New cities are hard.** In New Delhi, left out of training, the error rose to 5.8 m. Rescaling the predictions, using 5 tiles with known heights, brought it down to 4.2 m.
- **Test data leaks easily.** When the model had seen other photos of the test locations, building RMSE looked 17% better on average, over three training runs.
- **Input size matters.** Predicting in overlapping pieces, the size used in training, cut building RMSE on DFC2019 by 19% without retraining.

## How it works

1. **Predict** the height of every pixel with the fine-tuned model.
2. **Measure** each building: the median height inside its outline.
3. **Build** simple 3D blocks and show them in CesiumJS.

**Built with** PyTorch, Hugging Face Transformers, ONNX Runtime, FastAPI, Rasterio and CesiumJS.

## Limits

- Tall buildings come out too short, and cities unlike the training data are less accurate.
- In a dense part of Kathmandu, it could not reliably tell taller buildings from shorter ones.
- The demo uses building outlines from the dataset. For your own images they come from the height map, so they are rough.
- The water slider only compares heights. It is not a flood model.

## Run it

Needs Python 3.11. The tests need no data or GPU.

```bash
git clone https://github.com/SreedasA/Sat2City.git
cd Sat2City
python -m venv venv
venv/Scripts/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
venv/Scripts/python -m pip install -r requirements.txt -e .
venv/Scripts/python -m pytest -q
```

On Linux or macOS, use `venv/bin/python`. [Setup guide →](docs/SETUP.md) covers the datasets, training, predicting on your own image and the API.

## Data and licence

The code is under the [MIT licence](LICENSE). The datasets and the base model keep their own terms: DFC2019 / US3D is CC-BY, Depth Anything V2-Small is Apache-2.0, and DFC2023 is used under its contest terms, so none of its images, labels or trained weights are shared here.

<details>
<summary>Acknowledgements and references</summary>

Thanks to JHU/APL and IARPA for the DFC2019 / US3D data, to the Aerospace Information Research Institute (Chinese Academy of Sciences), Universität der Bundeswehr München and GEOVIS Earth Technology for the DFC2023 data, and to the IEEE GRSS Image Analysis and Data Fusion Technical Committee for organising both contests.

1. B. Le Saux, N. Yokoya, R. Hänsch and M. Brown, "2019 IEEE GRSS Data Fusion Contest: Large-Scale Semantic 3D Reconstruction," *IEEE Geoscience and Remote Sensing Magazine*, vol. 7, no. 4, pp. 33–36, 2019. doi:[10.1109/MGRS.2019.2949679](https://doi.org/10.1109/MGRS.2019.2949679)
2. M. Bosch, K. Foster, G. Christie, S. Wang, G. D. Hager and M. Brown, "Semantic Stereo for Incidental Satellite Images," *IEEE Winter Conference on Applications of Computer Vision (WACV)*, pp. 1524–1532, 2019. doi:[10.1109/WACV.2019.00167](https://doi.org/10.1109/WACV.2019.00167)
3. 2023 IEEE GRSS Data Fusion Contest. Online: [www.grss-ieee.org/technical-committees/image-analysis-and-data-fusion/](https://www.grss-ieee.org/technical-committees/image-analysis-and-data-fusion/). Dataset doi:[10.21227/mrnt-8w27](https://doi.org/10.21227/mrnt-8w27)
4. X. Huang, L. Ren, C. Liu, Y. Wang, H. Yu, M. Schmitt, R. Hänsch, X. Sun, H. Huang and H. Mayer, "Urban Building Classification (UBC) – A Dataset for Individual Building Detection and Classification from Satellite Imagery," *IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, pp. 1413–1421, 2022. doi:[10.1109/CVPRW56347.2022.00147](https://doi.org/10.1109/CVPRW56347.2022.00147)
5. L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng and H. Zhao, "Depth Anything V2," *Advances in Neural Information Processing Systems (NeurIPS)*, 2024. arXiv:[2406.09414](https://arxiv.org/abs/2406.09414)
6. Z. Hong, T. Wu, Z. Xu and W. Zhao, "Depth2Elevation: Scale Modulation With Depth Anything Model for Single-View Remote Sensing Image Height Estimation," *IEEE Transactions on Geoscience and Remote Sensing*, vol. 63, 2025. doi:[10.1109/TGRS.2025.3564820](https://doi.org/10.1109/TGRS.2025.3564820)

</details>
