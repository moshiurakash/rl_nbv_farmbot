"""
Procedural demo plants, so the pipeline runs WITHOUT downloading Pheno4D (one-command smoke test).

Each plant is a vertical stem (label 1) with 4-8 flat elliptical leaves (label 2) at random heights and
directions, voxelised at 5 mm, and saved in the same .npz format as tools/convert_pheno4d.py writes. File
names reuse the Pheno4D plant ids (M01..M07, T01..T07), so config_demo.yaml keeps the same train / test
split. These are NOT real plants: results on them only show that the code runs, not how well it works.

    python tools/make_demo_plants.py --out data/demo_plants        # 28 plants, ~1 min
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_pheno4d import observable_counts

IDS = [f"M{i:02d}" for i in range(1, 8)] + [f"T{i:02d}" for i in range(1, 8)]


def make_plant(rng):
    h = int(rng.integers(50, 90))                    # 25-45 cm tall
    size = 70
    g = np.zeros((size, size, h + 4), np.int8)
    c = size // 2
    xx, yy = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    stem = (xx - c) ** 2 + (yy - c) ** 2 <= 2
    g[stem, :h] = 1
    for _ in range(int(rng.integers(4, 9))):
        z0 = int(rng.integers(h // 5, h))
        ang = rng.uniform(0, 2 * np.pi)
        length, width = rng.uniform(12, 24), rng.uniform(4, 8)
        tilt = rng.uniform(-0.4, 0.4)                # rise or droop along the leaf
        u = (xx - c) * np.cos(ang) + (yy - c) * np.sin(ang)       # along the leaf
        v = -(xx - c) * np.sin(ang) + (yy - c) * np.cos(ang)      # across
        leaf = ((u - length / 2) / (length / 2)) ** 2 + (v / (width / 2)) ** 2 <= 1
        z = np.clip(np.round(z0 + tilt * u).astype(int), 0, g.shape[2] - 1)
        g[xx[leaf], yy[leaf], z[leaf]] = 2
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo_plants")
    ap.add_argument("--per-id", type=int, default=2, help="plants per Pheno4D id")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for pid in IDS:
        for k in range(args.per_id):
            g = make_plant(rng)
            obs_occ, obs_roi = observable_counts(g)
            np.savez_compressed(os.path.join(args.out, f"{pid}_demo{k}.npz"), voxels=g,
                                species="maize" if pid[0] == "M" else "tomato", plant_id=pid,
                                date=f"demo{k}", voxel_mm=5.0, obs_occ=obs_occ, obs_roi=obs_roi)
    print(f"{len(IDS) * args.per_id} demo plants -> {args.out}")


if __name__ == "__main__":
    main()
