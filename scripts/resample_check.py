"""Does resizing an image to the training pixel size help when its pixel size is different?

Takes a run's own test tiles, resizes the images to pretend they came at another pixel size, and
predicts with and without resizing back to the training size. Same scenes and same sensor, so only
the pixel size changes. Finer sizes are interpolated: they add no detail, they only test the scale.

Usage: python scripts/resample_check.py RUN_NAME [--n 80]
Writes <run>/resample_check.json.
"""

import argparse
import json

from sat2city.config import load_paths
from sat2city.eval.benchmark import GSD, BuildingPool, load_split, make_bench, sample_ids
from sat2city.eval.metrics import PixelAccumulator
from sat2city.infer import load_run, predict_large, resize

TEST_SPLIT = {"dfc19": "tile", "dfc23": "block_clean"}
FACTORS = (0.6, 1.0, 1.5, 2.0, 3.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=80)
    args = ap.parse_args()

    run = load_run(args.run)
    dataset = run.cfg["dataset"]
    bench = make_bench(dataset, load_paths()["processed"])
    ids = sample_ids(load_split(dataset, TEST_SPLIT[dataset])["test"], args.n, seed=0)
    scores = {(f, fix): (PixelAccumulator(), BuildingPool()) for f in FACTORS for fix in (False, True)}
    for sid in ids:
        rgb, ref, building, labels = bench.load(sid)
        h, w = ref.shape
        for factor in FACTORS:
            seen = resize(rgb, (round(h / factor), round(w / factor))).round().clip(0, 255).astype("uint8")
            for fix in (False, True):
                height = resize(predict_large(run.model, seen, scale=factor if fix else 1.0), (h, w))
                pixels, buildings = scores[factor, fix]
                pixels.update(height, ref, building)
                buildings.update(height, ref, labels)

    out = {"run": args.run, "n_tiles": len(ids), "rows": []}
    for (factor, fix), (pixels, buildings) in scores.items():
        b = buildings.compute()["all"]
        row = {"gsd": round(GSD[dataset] * factor, 2), "resampled": fix, "building_rmse": pixels.compute()["rmse"],
               "building_mae": b["mae"], "bias": b["bias"], "floor_pm1": b["floor_pm1"]}
        out["rows"].append(row)
        print(row)
    (run.dir / "resample_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
