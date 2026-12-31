"""Collect the viewer, demo tiles and browser models into one folder, ready for a static Hugging Face Space.

The two model files are also copied to web/model/, which turns on uploads in the local viewer.
Only a DFC2019 run is allowed: DFC2023's terms for sharing trained weights aren't clear (docs/DATA.md).

Usage: python scripts/export_onnx.py p2d_dfc19_tile --size 518
       python scripts/build_space.py [--run p2d_dfc19_tile] [--out S:/sat2city-data/space]
"""

import argparse
import json
import shutil
from pathlib import Path

from sat2city.config import REPO_ROOT, load_paths

WEB = REPO_ROOT / "web"


def main():
    data_root = load_paths()["data_root"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="p2d_dfc19_tile")
    ap.add_argument("--out", type=Path, default=data_root / "space")
    args = ap.parse_args()

    run = data_root / "runs" / args.run
    if json.loads((run / "config.json").read_text())["dataset"] != "dfc19":
        raise SystemExit(f"{args.run} was not trained on DFC2019, so its weights can't be published")

    (WEB / "model").mkdir(exist_ok=True)
    (args.out / "model").mkdir(parents=True, exist_ok=True)
    for kind in ("fp16", "int8"):
        for folder in (WEB, args.out):
            shutil.copy(run / "onnx" / f"518_{kind}.onnx", folder / "model" / f"height_518_{kind}.onnx")
    for path in [WEB / "index.html", *WEB.glob("*.js"), REPO_ROOT / "deploy" / "space" / "README.md"]:
        shutil.copy(path, args.out)
    shutil.copytree(WEB / "demo", args.out / "demo", dirs_exist_ok=True)

    files = [p for p in args.out.rglob("*") if p.is_file()]
    print(f"{args.out}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
