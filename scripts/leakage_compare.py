"""Leakage study: compare model A (test locations unseen) and B (other views of them seen in training).

Both are scored on the same 205 views of 14 locations. Views of one location are not independent,
so the interval comes from resampling locations, not views.

Usage: python scripts/leakage_compare.py [--a p2d_dfc19_tile] [--b p3_leak_b]
Writes <run b>/leakage_compare.json.
"""

import argparse
import json

import numpy as np

from sat2city.config import load_paths
from sat2city.eval.benchmark import load_split, make_bench, predict_tile
from sat2city.infer import load_run


def rmse(sq_err, n):
    return np.sqrt(sq_err.sum(-1) / n.sum(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="p2d_dfc19_tile")
    ap.add_argument("--b", default="p3_leak_b")
    args = ap.parse_args()

    views = load_split("dfc19", "leak_a")["test"]
    assert set(views) == set(load_split("dfc19", "leak_b")["test"])
    locations = sorted({v.rsplit("_", 1)[0] for v in views})
    bench = make_bench("dfc19", load_paths()["processed"])
    models = [load_run(args.a).model, load_run(args.b).model]

    sq_err = np.zeros((2, len(locations)))
    n = np.zeros(len(locations))
    for view in views:
        rgb, ref, building, _ = bench.load(view)
        k = locations.index(view.rsplit("_", 1)[0])
        mask = building & np.isfinite(ref)
        n[k] += mask.sum()
        for m, model in enumerate(models):
            sq_err[m, k] += ((predict_tile(model, rgb) - ref)[mask].astype(np.float64) ** 2).sum()

    has_buildings = n > 0  # one Omaha location is empty
    locations = [loc for loc, keep in zip(locations, has_buildings) if keep]
    sq_err, n = sq_err[:, has_buildings], n[has_buildings]

    per_location = np.sqrt(sq_err / n)
    draw = np.random.default_rng(0).integers(0, len(locations), (10_000, len(locations)))
    gap = rmse(sq_err[1][draw], n[draw]) - rmse(sq_err[0][draw], n[draw])
    out = {"a": args.a, "b": args.b,
           "building_rmse": [round(float(rmse(s, n)), 3) for s in sq_err],
           "gap_ci95": [round(float(v), 3) for v in np.percentile(gap, [2.5, 97.5])],
           "locations_better_in_b": int((per_location[1] < per_location[0]).sum()),
           "per_location": {loc: [round(float(v), 2) for v in per_location[:, k]] for k, loc in enumerate(locations)}}
    (load_paths()["data_root"] / "runs" / args.b / "leakage_compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
