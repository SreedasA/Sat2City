"""Is a DFC2019 tile better predicted whole or in smaller overlapping windows?

Pick the size on validation views, then score only that size and the whole tile (1022) on the test views.

Usage: python scripts/window_check.py RUN_NAME [--part val|test] [--checkpoint best|last] [--sizes 518 770 1022] [--n 150]
Writes <run>/window_check_<part>.json, including building-pixel RMSE per location.
"""

import argparse
import json
from collections import defaultdict

from sat2city.config import load_paths
from sat2city.eval.benchmark import BuildingPool, load_split, make_bench, sample_ids
from sat2city.eval.metrics import PixelAccumulator
from sat2city.infer import load_run, predict_large


class Score:
    def __init__(self):
        self.pixels, self.building, self.pool = PixelAccumulator(), PixelAccumulator(), BuildingPool()
        self.locations = defaultdict(PixelAccumulator)

    def update(self, location, height, ref, mask, labels):
        self.pixels.update(height, ref)
        self.building.update(height, ref, mask)
        self.pool.update(height, ref, labels)
        if mask.any():
            self.locations[location].update(height, ref, mask)

    def result(self):
        return {"rmse": self.pixels.compute()["rmse"], "building_rmse": self.building.compute()["rmse"],
                "per_building": self.pool.compute(),
                "locations": {k: a.compute()["rmse"] for k, a in sorted(self.locations.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best")
    ap.add_argument("--part", choices=["val", "test"], default="val")
    ap.add_argument("--sizes", type=int, nargs="+", default=[518, 770, 1022])
    ap.add_argument("--n", type=int, default=150)
    args = ap.parse_args()

    run = load_run(args.run, args.checkpoint)
    bench = make_bench("dfc19", load_paths()["processed"])
    # Same sampling seeds as training and testing, so the test views are the reported ones.
    ids = sample_ids(load_split("dfc19", "tile")[args.part], args.n, seed=0 if args.part == "test" else 1)
    scores = {size: Score() for size in args.sizes}
    for sid in ids:
        rgb, ref, mask, labels = bench.load(sid)
        for size, score in scores.items():
            score.update(sid[:7], predict_large(run.model, rgb, window=size), ref, mask, labels)

    out = {str(size): score.result() for size, score in scores.items()}
    (run.dir / f"window_check_{args.part}.json").write_text(json.dumps(out, indent=1))
    for size, r in out.items():
        b = r["per_building"]["all"]
        print(f"{args.run} {args.part} {size}: RMSE {r['rmse']} B-RMSE {r['building_rmse']} "
              f"bld MAE {b['mae']} bias {b['bias']} floor±1 {b['floor_pm1']}")


if __name__ == "__main__":
    main()
