"""Score a DFC2019 run on DFC2023, or the other way round.

Each image is scored as it is ("native") and resized to the training pixel size first ("resampled").

Usage: python scripts/cross_dataset_check.py RUN_NAME [--checkpoint best]
Writes <run>/cross_dataset_<checkpoint>.json.
"""

import argparse
import json

from sat2city.config import load_paths
from sat2city.eval.benchmark import GSD, evaluate_model, load_split, make_bench, sample_ids
from sat2city.infer import load_run

TARGET = {"dfc19": ("tile", 150), "dfc23": ("block_clean", 170)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best")
    args = ap.parse_args()

    paths = load_paths()
    run_dir, cfg, model, _ = load_run(args.run, args.checkpoint)

    src = cfg["dataset"]
    tgt = "dfc23" if src == "dfc19" else "dfc19"
    split, n = TARGET[tgt]
    ids = sample_ids(load_split(tgt, split)["test"], n, seed=0)
    bench = make_bench(tgt, paths["processed"])
    out = {"run": args.run, "checkpoint": args.checkpoint, "trained_on": src, "tested_on": f"{tgt}_{split}"}
    for mode, scale in (("native", 1.0), ("resampled", GSD[tgt] / GSD[src])):
        r = evaluate_model(model, bench, ids, scale=scale)
        out[mode] = r | {"scale": round(scale, 4)}
        a, b, p = r["all"], r["building"], r["per_building"]
        print(f"{mode:9s} x{scale:.3f}: RMSE {a['rmse']} | B-RMSE {b['rmse']} | bld MAE {p['all']['mae']} "
              f"bias {p['all']['bias']} floor±1 {p['all']['floor_pm1']} | 30+ MAE {p['30+'].get('mae')} bias {p['30+'].get('bias')}")
    (run_dir / f"cross_dataset_{args.checkpoint}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
