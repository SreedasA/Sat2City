"""Control for the Jacksonville -> Omaha test: both cities, but as few images as Jacksonville alone.

Takes whole locations at random from the tile split's training set, half the images from each city,
until it has about as many images as `cross_city_jax2oma` trains on. Val and test stay the same.

Usage: python scripts/make_small_tile_split.py   (writes configs/splits/dfc19_tile_small.json)
"""

import json
import random
from collections import defaultdict

from sat2city.config import REPO_ROOT
from sat2city.eval.benchmark import load_split


def main():
    split = load_split("dfc19", "tile")
    target = len(load_split("dfc19", "cross_city_jax2oma")["train"])
    by_location = defaultdict(list)
    for view in split["train"]:
        by_location[view.rsplit("_", 1)[0]].append(view)

    rng = random.Random(0)
    train = []
    for city in ("JAX", "OMA"):
        locations = sorted(loc for loc in by_location if loc.startswith(city))
        rng.shuffle(locations)
        picked = []
        while len(picked) < target / 2:
            picked += by_location[locations.pop()]
        train += picked[: round(target / 2)]
    split["train"] = sorted(train)
    (REPO_ROOT / "configs" / "splits" / "dfc19_tile_small.json").write_text(json.dumps(split))
    print({k: len(v) for k, v in split.items()}, "locations:", len({v.rsplit("_", 1)[0] for v in train}))


if __name__ == "__main__":
    main()
