"""Image -> height map (GeoTIFF) -> LoD1 buildings (GeoJSON).

Footprint sources (`--footprints`):
  reference  benchmark building instances (DFC19 CLS==6 components / DFC23 annotations); for demos
             on benchmark tiles, clearly labelled "reference footprints".
  height     connected blobs where predicted height >= --min-height. Works on any image but also
             picks up trees and other tall non-building objects (Phase 1 placeholder until a
             building-mask head exists).

Georeferenced inputs keep their CRS/transform; non-georeferenced inputs (DFC19) are placed in a
local frame around --origin lon,lat with --gsd metres/pixel (approximate placement).

Usage:
  python -m sat2city.infer --checkpoint RUN/best.pt --dataset dfc23 --ids SV_NewDelhi_...tif [...] --out web/data/x.geojson
  python -m sat2city.infer --checkpoint RUN/best.pt --image any.tif --footprints height --origin -81.66,30.33 --gsd 0.3 --out x.geojson
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio.errors import NotGeoreferencedWarning

from sat2city.config import load_paths
from sat2city.data.datasets import multiple_of_14
from sat2city.data.io import read_rgb
from sat2city.eval.benchmark import GSD, make_bench, predict_tile
from sat2city.eval.metrics import label_buildings
from sat2city.geo.lod1 import instances_to_features, instances_to_features_geo, write_geojson
from sat2city.models import build_model
from sat2city.models.dav2 import DAV2_SMALL
from sat2city.onnx_model import OnnxHeight, cuda_available

TILE, OVERLAP = 1022, 128
DFC19_WINDOW = 518  # better than whole tiles for DAv2 on DFC19, see DECISIONS D21


def load_model(checkpoint: str | Path, device: str = "cuda") -> torch.nn.Module:
    """Load a run's .pt checkpoint, or one of its exports in <run>/onnx/.

    The run's config.json gives the architecture (DAv2 if absent) and, through its dataset, the
    pixel size the model was trained at (`model.gsd`, None if unknown). `model.window` is the window
    side predict_large uses.
    """
    paths = load_paths()
    checkpoint = Path(checkpoint)
    is_onnx = checkpoint.suffix == ".onnx"
    cfg_path = (checkpoint.parent.parent if is_onnx else checkpoint.parent) / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    if is_onnx:
        model = OnnxHeight(checkpoint, device if cuda_available() else "cpu")
    else:
        model = build_model(cfg.get("model", DAV2_SMALL), cache_dir=str(paths["cache"]), pretrained=False)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        model = model.to(device)
    model.gsd = GSD.get(cfg.get("dataset"))
    is_unet = cfg.get("model", DAV2_SMALL).startswith("unet")
    model.window = DFC19_WINDOW if cfg.get("dataset") == "dfc19" and not is_unet else TILE
    return model.eval()


class Run(NamedTuple):
    dir: Path
    cfg: dict
    model: torch.nn.Module
    epoch: int | None


def load_run(name: str, checkpoint: str = "best", device: str = "cuda") -> Run:
    """Load a training run by name. last.pt holds the full training state, best.pt only weights."""
    paths = load_paths()
    run_dir = paths["data_root"] / "runs" / name
    cfg = json.loads((run_dir / "config.json").read_text())
    state = torch.load(run_dir / f"{checkpoint}.pt", map_location="cpu", weights_only=False)
    epoch = None
    if "model" in state:
        epoch, state = state.get("epoch"), state["model"]
    model = build_model(cfg["model"], cache_dir=str(paths["cache"]), pretrained=False)
    model.load_state_dict(state)
    return Run(run_dir, cfg, model.to(device).eval(), epoch)


def window_starts(length: int, window: int) -> list[int]:
    """Start positions of overlapping windows that cover `length`; the last one ends at the border."""
    last = max(length - window, 0)
    starts = list(range(0, last + 1, window - OVERLAP))
    if starts[-1] != last:
        starts.append(last)
    return starts


def resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of an (H,W) or (H,W,C) array, anti-aliased when shrinking."""
    x = torch.from_numpy(np.ascontiguousarray(image)).float()
    x = x.permute(2, 0, 1)[None] if x.ndim == 3 else x[None, None]
    y = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=size[0] < image.shape[0])[0]
    return (y.permute(1, 2, 0) if image.ndim == 3 else y[0]).numpy()


def predict_large(model, rgb: np.ndarray, device: str = "cuda", scale: float = 1.0,
                  window: int | None = None) -> np.ndarray:
    """Whole-image prediction; images larger than one window are processed in overlapping
    windows blended with a linear ramp so seams don't show.

    scale (image GSD / training GSD) resizes the image before prediction, so that a building covers
    as many pixels as in training. The height map comes back at the image's own size.

    window is the window side in pixels, by default the model's own (`model.window`) or TILE.
    ONNX exports have a fixed size and ignore it.
    """
    if scale != 1.0:
        h, w = rgb.shape[:2]
        size = (max(round(h * scale), 14), max(round(w * scale), 14))
        scaled = resize(rgb, size).round().clip(0, 255).astype(np.uint8)
        return resize(predict_large(model, scaled, device, window=window), (h, w))

    fixed = getattr(model, "input_size", None)  # ONNX exports accept one size only
    window = fixed or window or getattr(model, "window", TILE)
    h, w = rgb.shape[:2]
    if fixed:
        rgb = np.pad(rgb, ((0, max(window - h, 0)), (0, max(window - w, 0)), (0, 0)), mode="symmetric")
        one_window = multiple_of_14(rgb.shape[0]) == multiple_of_14(rgb.shape[1]) == window
    else:
        one_window = h <= window + 14 and w <= window + 14
    if one_window:
        return predict_tile(model, rgb, device)[:h, :w]

    full_h, full_w = rgb.shape[:2]
    out = np.zeros((full_h, full_w), np.float32)
    weight = np.zeros((full_h, full_w), np.float32)
    ramp = np.minimum(np.arange(window) + 1, OVERLAP).astype(np.float32) / OVERLAP
    win = np.minimum.outer(np.minimum(ramp, ramp[::-1]), np.minimum(ramp, ramp[::-1]))
    for y in window_starts(full_h, window):
        for x in window_starts(full_w, window):
            p = predict_tile(model, rgb[y:y + window, x:x + window], device)
            wy, wx = p.shape
            out[y:y + wy, x:x + wx] += p * win[:wy, :wx]
            weight[y:y + wy, x:x + wx] += win[:wy, :wx]
    return (out / np.maximum(weight, 1e-6))[:h, :w]


def raster_gsd(path: Path) -> float | None:
    """Pixel size in metres from the file's georeference, or None if it has none."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            if not src.crs:
                return None
            if src.crs.is_geographic:
                lat = np.radians((src.bounds.top + src.bounds.bottom) / 2)
                return float(abs(src.transform.e) * 111_320 * np.sqrt(np.cos(lat)))
            return float(np.sqrt(abs(src.transform.determinant)) * src.crs.linear_units_factor[1])


def write_height_tif(path: Path, height: np.ndarray, profile_src: Path | None) -> None:
    profile = {"driver": "GTiff", "dtype": "float32", "count": 1, "width": height.shape[1],
               "height": height.shape[0], "compress": "deflate"}
    if profile_src is not None:
        with rasterio.open(profile_src) as src:
            if src.crs:
                profile |= {"crs": src.crs, "transform": src.transform}
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(height.astype(np.float32), 1)


def buildings_for(height, rgb_path: Path, labels, origin, gsd, min_height):
    """Returns (features, placement) where placement is 'georeferenced' or 'local'."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(rgb_path) as src:
            crs, transform = src.crs, src.transform
    if crs:
        return instances_to_features_geo(labels, height, transform, crs, min_height=min_height), "georeferenced"
    return instances_to_features(labels, height, gsd, origin, min_height=min_height), "local"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", choices=["dfc19", "dfc23"])
    ap.add_argument("--ids", nargs="*", default=[], help="benchmark sample ids / tile names")
    ap.add_argument("--image", nargs="*", default=[], help="arbitrary RGB rasters")
    ap.add_argument("--footprints", choices=["reference", "height"], default="reference")
    ap.add_argument("--min-height", type=float, default=2.5)
    ap.add_argument("--origin", default="-81.6581,30.3270", help="lon,lat for non-georeferenced images")
    ap.add_argument("--gsd", type=float, help="m/pixel; read from the file if it is georeferenced")
    ap.add_argument("--no-resample", action="store_true", help="don't resize images to the training pixel size")
    ap.add_argument("--out", required=True, help="output GeoJSON (height GeoTIFFs go next to it)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    paths = load_paths()
    model = load_model(args.checkpoint, args.device)
    origin = tuple(float(v) for v in args.origin.split(","))
    out = Path(args.out)
    feats, stats = [], []

    jobs = []
    if args.ids:
        bench = make_bench(args.dataset, paths["processed"])
        for sid in args.ids:
            rgb_path = (bench.root / f"{sid}_RGB.tif") if args.dataset == "dfc19" else (bench.root / "rgb" / sid)
            jobs.append((sid, rgb_path, bench))
    jobs += [(Path(p).stem, Path(p), None) for p in args.image]

    for i, (name, rgb_path, bench) in enumerate(jobs):
        t0 = time.perf_counter()
        if bench is not None:
            rgb, _, _, ref_labels = bench.load(name)
            gsd, scale = GSD[args.dataset], 1.0
        else:
            rgb, ref_labels = read_rgb(rgb_path), None
            gsd = args.gsd or raster_gsd(rgb_path)
            scale = gsd / model.gsd if gsd and model.gsd and not args.no_resample else 1.0
            gsd = gsd or model.gsd or 0.5
        height = predict_large(model, rgb, args.device, scale)
        t1 = time.perf_counter()
        if args.footprints == "reference" and ref_labels is not None:
            labels = ref_labels
        else:
            labels = label_buildings(height >= args.min_height, min_pixels=20)
        tile_origin = (origin[0] + i * 0.015, origin[1])  # spread local-frame tiles apart
        f, placement = buildings_for(height, rgb_path, labels, tile_origin, gsd, args.min_height)
        for x in f:
            x["properties"]["tile"] = name
        feats += f
        write_height_tif(out.parent / f"{Path(name).stem}_height.tif", height, rgb_path)
        stats.append({"tile": name, "buildings": len(f), "placement": placement,
                      "gsd": round(gsd, 3), "scale": round(scale, 3),
                      "predict_s": round(t1 - t0, 2), "lod1_s": round(time.perf_counter() - t1, 2)})

    write_geojson(feats, out, meta={"checkpoint": str(args.checkpoint), "footprints": args.footprints,
                                    "placement": sorted({s["placement"] for s in stats})})
    print(json.dumps({"out": str(out), "buildings": len(feats), "tiles": stats}, indent=1))


if __name__ == "__main__":
    main()
