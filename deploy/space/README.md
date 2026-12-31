---
title: Sat2City3D
emoji: 🏙️
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: cc-by-4.0
---

One satellite image to simple 3D buildings, in your browser. Code and results: https://github.com/SreedasA/Sat2City

Pick a demo tile, or choose your own image and enter its pixel size (GeoTIFFs usually carry it). The model runs on your device and the image isn't uploaded.

**Limits.** The model learned from Jacksonville and Omaha, which are mostly low-rise. Heights in other places, and of tall buildings, can be far off. Footprints come from the height map, so trees can show up as buildings.

**Data.** Trained on DFC2019 / US3D (CC-BY). The authors would like to thank the Johns Hopkins University Applied Physics Laboratory and IARPA for providing the data used in this study, and the IEEE GRSS Image Analysis and Data Fusion Technical Committee for organizing the Data Fusion Contest. Le Saux et al., 2019 IEEE GRSS Data Fusion Contest.

**Base model.** Depth Anything V2-Small (Apache-2.0).
