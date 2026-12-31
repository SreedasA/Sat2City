"""Compare a run's ONNX exports with PyTorch: speed, and accuracy on the run's test set.

Speed is the model call alone on one real test tile (median of 30 after 5 warm-up calls), including
copying the image in and the heights out. Run it with nothing else using the GPU or CPU.

Usage: python scripts/check_onnx.py RUN_NAME {speed,accuracy} --backend torch|fp32|fp16|int8
       [--device cuda|cpu] [--size 1022]
Writes <run>/onnx/<size>_<speed|accuracy>_<backend>_<device>.json.

The GPU needs a CUDA 12 build of ONNX Runtime (1.23.2) on PYTHONPATH; see DECISIONS D19.
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from sat2city.config import load_paths
from sat2city.eval.benchmark import evaluate_model, load_split, make_bench, sample_ids
from sat2city.infer import load_run
from sat2city.models.dav2 import normalize
from sat2city.onnx_model import OnnxHeight

TEST = {"dfc19": ("tile", 150, 1022), "dfc23": ("block_clean", 170, 518)}


def speed(model, rgb, size, device, repeats=30, warmup=5):
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]
    x = F.interpolate(normalize(x), size=(size, size), mode="bilinear", align_corners=False)
    times = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for _ in range(warmup + repeats):
            t0 = time.perf_counter()
            model(x.to(device) if not isinstance(model, OnnxHeight) else x).float().cpu()
            times.append(time.perf_counter() - t0)
    ms = np.array(times[warmup:]) * 1000
    return {"median_ms": round(float(np.median(ms)), 1), "p10_ms": round(float(np.percentile(ms, 10)), 1),
            "p90_ms": round(float(np.percentile(ms, 90)), 1), "repeats": repeats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("what", choices=["speed", "accuracy"])
    ap.add_argument("--backend", choices=["torch", "fp32", "fp16", "int8"], required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--size", type=int)
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    paths = load_paths()
    run_dir = paths["data_root"] / "runs" / args.run
    dataset = json.loads((run_dir / "config.json").read_text())["dataset"]
    split, n, test_size = TEST[dataset]
    size = args.size or test_size
    if args.backend == "torch":
        model = load_run(args.run, device=args.device).model
    else:
        model = OnnxHeight(run_dir / "onnx" / f"{size}_{args.backend}.onnx", args.device)

    ids = sample_ids(load_split(dataset, split)["test"], n, seed=0)
    bench = make_bench(dataset, paths["processed"])
    if args.what == "speed":
        res = speed(model, bench.load(ids[0])[0], size, args.device, args.repeats)
        print(args.run, args.backend, args.device, size, res)
    else:
        t0 = time.perf_counter()
        res = evaluate_model(model, bench, ids, device=args.device)
        p = res["per_building"]["all"]
        print(f"{args.run} {args.backend} {args.device}: RMSE {res['all']['rmse']} B-RMSE {res['building']['rmse']} "
              f"bld MAE {p['mae']} floor±1 {p['floor_pm1']} ({time.perf_counter() - t0:.0f} s)")
    out = run_dir / "onnx" / f"{size}_{args.what}_{args.backend}_{args.device}.json"
    out.write_text(json.dumps(res | {"run": args.run, "backend": args.backend, "device": args.device, "size": size}, indent=1))


if __name__ == "__main__":
    main()
