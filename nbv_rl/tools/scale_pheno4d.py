"""
Resize the converted Pheno4D plants to the size of the plants in the physical FarmBot test.

Pheno4D was scanned early in growth (tomatoes are mostly 4-18 cm tall), but the real test plants will
be 30-50 cm. So each scan is scaled UNIFORMLY (shape kept) to a target height drawn at random in
[--min-h, --max-h] cm, but never wider than --max-w cm (seedlings are wide and flat; scaling them to
40 cm height alone would make them a metre wide). Then the number of stem / leaf voxels that can be
seen from outside is recomputed, so coverage stays "fraction of what is observable".

    python tools/scale_pheno4d.py --src data/pheno4d --out data/pheno4d_farmbot --min-h 30 --max-h 50 --max-w 35

Writes the same .npz format as convert_pheno4d.py (+ 'scale'), so a config only needs
    pheno4d_dir: data/pheno4d_farmbot
Voxel size stays 5 mm; enlarged scans are upsampled by nearest neighbour (a little blocky, fine for
coverage). Scans with fewer than --min-leaf leaf voxels BEFORE scaling are skipped (no real plant to see).
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_pheno4d import observable_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/pheno4d")
    ap.add_argument("--out", default="data/pheno4d_farmbot")
    ap.add_argument("--min-h", type=float, default=30.0, help="cm")
    ap.add_argument("--max-h", type=float, default=50.0, help="cm")
    ap.add_argument("--max-w", type=float, default=35.0, help="cm, widest horizontal extent")
    ap.add_argument("--min-leaf", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    files = sorted(glob.glob(os.path.join(args.src, "*.npz")))
    print(f"{len(files)} scans -> {args.out}: height {args.min_h}-{args.max_h} cm, width <= {args.max_w} cm")
    for k, f in enumerate(files, 1):
        target_h = rng.uniform(args.min_h, args.max_h)          # drawn for every file: stable per name
        d = np.load(f)
        v, mm = d["voxels"], float(d["voxel_mm"])
        name = os.path.basename(f)
        out = os.path.join(args.out, name)
        if (v == 2).sum() < args.min_leaf:
            print(f"[{k}/{len(files)}] {name}: seedling, skipped"); continue
        if os.path.exists(out):
            print(f"[{k}/{len(files)}] {name}: exists"); continue
        t0 = time.time()
        h_cm, w_cm = v.shape[2] * mm / 10, max(v.shape[:2]) * mm / 10
        s = min(target_h / h_cm, args.max_w / w_cm)
        g = zoom(v, s, order=0) if abs(s - 1) > 1e-3 else v.copy()   # order 0 keeps the labels 0/1/2
        obs_occ, obs_roi = observable_counts(g)
        np.savez_compressed(out, voxels=g, species=d["species"], plant_id=d["plant_id"], date=d["date"],
                            voxel_mm=mm, obs_occ=obs_occ, obs_roi=obs_roi, scale=s)
        print(f"[{k}/{len(files)}] {name}: {h_cm:.0f} x {w_cm:.0f} cm -> x{s:.2f} -> "
              f"{g.shape[2] * mm / 10:.0f} cm tall, {max(g.shape[:2]) * mm / 10:.0f} cm wide | "
              f"stem {int((g == 1).sum())} / leaf {int((g == 2).sum())} voxels (observable {obs_occ} / {obs_roi}) "
              f"| {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
