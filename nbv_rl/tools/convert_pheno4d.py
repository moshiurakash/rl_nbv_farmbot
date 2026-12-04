"""
Convert Pheno4D point clouds into small voxel grids the NBV environment can use.

Works with both download formats:
  * University of Bonn zip  : .txt / .xyz  (columns: x y z [label] [label_tip])
  * Hugging Face (Voxel51)  : .pcd         (fields x y z label | label_collar label_tip)

Only LABELLED scans are used (their soil label lets us remove the pot cleanly).
For every scan this script:
  1. reads the points and the per-point label   (0 = soil, 1 = stem, >= 2 = leaf id)
  2. removes the soil
  3. finds which axis points "up" (from soil towards plant) and rotates it to +z
  4. converts units to millimetres (auto-detects metres)
  5. voxelizes at --voxel-mm (default 5 mm):   1 = stem (occupied), 2 = leaf (ROI)
  6. counts how many stem / leaf voxels are visible from ~100 camera views around the plant
     ("observable" cells, like the authors' precomputed ratios)
and saves  <out>/<PlantID>_<date>.npz  (a few KB each).

    python tools/convert_pheno4d.py --src ~/Downloads/Pheno4D --out data/pheno4d
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbv.raycast import sense            # same camera simulator as the environment


# --------------------------------------------------------------------------------------- reading
def read_pcd(path):
    """Minimal PCD reader (ascii + binary). Returns (points Nx3, labels N or None)."""
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            if not line or line.startswith("#"):
                continue
            key, *vals = line.split()
            header[key.upper()] = vals
            if key.upper() == "DATA":
                break
        fields, sizes = header["FIELDS"], [int(s) for s in header["SIZE"]]
        types, counts = header["TYPE"], [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
        n = int(header["POINTS"][0])
        mode = header["DATA"][0].lower()
        if mode == "ascii":
            arr = np.loadtxt(f, dtype=np.float64, ndmin=2)
            cols = {name: arr[:, i] for i, name in enumerate(fields)}
        elif mode == "binary":
            kind = {"F": "f", "I": "i", "U": "u"}
            dt = np.dtype([(name, f"<{kind[t]}{s}", (c,) if c > 1 else ())
                           for name, s, t, c in zip(fields, sizes, types, counts)])
            arr = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
            cols = {name: arr[name].astype(np.float64) for name in fields}
        else:
            raise ValueError(f"{path}: PCD data mode '{mode}' not supported (need ascii or binary)")
    pts = np.stack([cols["x"], cols["y"], cols["z"]], axis=1)
    if "label_collar" in cols and "label_tip" in cols:            # maize
        return pts, maize_labels(pts, cols["label_collar"].round().astype(np.int64),
                                 cols["label_tip"].round().astype(np.int64))
    if "label" in cols:                                           # tomato
        return pts, cols["label"].round().astype(np.int64)
    return pts, None


def read_txt(path):
    """Bonn format: whitespace-separated, no header. 3 cols = unlabelled, 4 = tomato, 5 = maize."""
    arr = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if arr.shape[1] >= 5:                                         # maize: collar + tip labels
        return arr[:, :3], maize_labels(arr[:, :3], arr[:, 3].round().astype(np.int64),
                                        arr[:, 4].round().astype(np.int64))
    labels = arr[:, 3].round().astype(np.int64) if arr.shape[1] >= 4 else None
    return arr[:, :3], labels


def maize_labels(pts, collar, tip):
    """
    Maize has two label columns. In the 'collar' column, young leaves that are still unrolling
    are counted as stem (label 1), so the stem looks huge. In the 'tip' column every leaf has its
    own id and the stem is one more id: the thin vertical part that the collar column also calls stem.
    Returns labels 0 soil / 1 stem / 2.. leaves, built from the tip column.
    """
    best, best_ratio = None, np.inf
    for k in np.unique(tip[tip > 0]):
        m = tip == k
        if m.sum() < 50 or (collar[m] == 1).mean() < 0.9:          # must be 'stem' in the collar column too
            continue
        horiz = np.ptp(pts[m, :2], 0).max()                         # z is up in the Bonn files
        ratio = horiz / max(np.ptp(pts[m, 2]), 1e-6)
        if ratio < best_ratio:
            best, best_ratio = k, ratio                             # thinnest + tallest = stem
    if best is None:                                              # fall back to the collar column
        return collar
    out = np.where(tip == 0, 0, 2)
    out[tip == best] = 1
    return out


def read_scan(path):
    return read_pcd(path) if path.lower().endswith(".pcd") else read_txt(path)


# ---------------------------------------------------------------------------------- processing
def upright(points, labels):
    """Rotate so the direction soil -> plant becomes +z. Returns plant points (mm) and plant labels."""
    soil, plant = labels == 0, labels > 0
    if soil.sum() < 10 or plant.sum() < 10:
        raise ValueError("needs both soil and plant points")
    d = points[plant].mean(0) - points[soil].mean(0)
    # the soil surface is a flat disk: 'up' is the axis along which the soil is thinnest
    # (more reliable than the plant centroid, which can lean sideways for bushy tomatoes)
    axis = int(np.argmin(points[soil].std(0)))
    up = np.zeros(3); up[axis] = np.sign(d[axis])
    rot, _ = Rotation.align_vectors([[0, 0, 1]], [up])            # rotate 'up' onto +z
    p = rot.apply(points[plant])
    if np.ptp(p[:, 2]) < 5:                                       # height < 5 units -> data is in metres
        p = p * 1000.0
    p -= [p[:, 0].min(), p[:, 1].min(), p[:, 2].min()]            # bounding box starts at 0, base at z = 0
    return p, labels[plant]


def voxelize(points_mm, labels, voxel_mm):
    idx = np.floor(points_mm / voxel_mm).astype(np.int64)
    grid = np.zeros(idx.max(0) + 1, dtype=np.uint8)
    lab = np.where(labels == 1, 1, 2).astype(np.uint8)            # stem -> 1 (occupied), leaves -> 2 (ROI)
    order = np.argsort(lab)                                       # write leaves last: leaf wins a shared voxel
    grid[idx[order, 0], idx[order, 1], idx[order, 2]] = lab[order]
    return grid


def look_at(pos, target):
    f = target - pos; f /= np.linalg.norm(f)
    left = np.cross([0.0, 0.0, 1.0], f)
    if np.linalg.norm(left) < 1e-6:
        left = np.array([0.0, 1.0, 0.0])
    left /= np.linalg.norm(left)
    return Rotation.from_matrix(np.column_stack([f, left, np.cross(f, left)]))


def observable_counts(plant, n_azimuth=24, elevations=(5, 25, 45, 70), pad=80):
    """Union of voxels seen from many views around the plant -> (#visible stem, #visible leaf)."""
    sx, sy, sz = plant.shape
    world = np.zeros((sx + 2 * pad, sy + 2 * pad, sz + pad), dtype=np.int8)
    world[pad:pad + sx, pad:pad + sy, :sz] = plant
    world += 1                                                    # 1 free, 2 stem, 3 leaf
    known = np.zeros_like(world)
    center = np.array([pad + sx / 2, pad + sy / 2, sz / 2])
    radius = max(sx, sy, sz) * 0.8 + 25
    cam = dict(hfov=80.0, vfov=60.0, hrays=80, vrays=60, sensor_range=int(2 * radius + 60))
    for el in np.radians(elevations):
        for az in np.linspace(0, 2 * np.pi, n_azimuth, endpoint=False):
            pos = center + radius * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            pos = np.clip(pos, 0, np.array(world.shape) - 1.001)
            sense(known, world, pos, look_at(pos, center), cam)
    return int((known == 2).sum()), int((known == 3).sum())


# ---------------------------------------------------------------------------------------- main
def scan_id(path):
    """'M01_0313_a.txt' -> ('M01', '0313');  also handles 'Maize01/...' style folders."""
    m = re.search(r"([MT])0?(\d)_(\d{4})", os.path.basename(path), re.I)
    if not m:
        return None
    return f"{m.group(1).upper()}0{m.group(2)}", m.group(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with the downloaded Pheno4D files (searched recursively)")
    ap.add_argument("--out", default="data/pheno4d")
    ap.add_argument("--voxel-mm", type=float, default=5.0)
    ap.add_argument("--no-observable", action="store_true", help="skip the (slower) observable-cell computation")
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N scans (for testing)")
    args = ap.parse_args()

    files = sorted(f for ext in ("pcd", "txt", "xyz")
                   for f in glob.glob(os.path.join(os.path.expanduser(args.src), "**", f"*.{ext}"), recursive=True))
    files = [f for f in files if scan_id(f) and "_a." in os.path.basename(f).lower()]   # labelled scans only
    if args.limit:
        files = files[:args.limit]
    if not files:
        sys.exit(f"No labelled Pheno4D scans (names like M01_0313_a.txt / .pcd) found under {args.src}")
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(files)} labelled scans -> {args.out}  (voxel {args.voxel_mm} mm)")

    for k, path in enumerate(files, 1):
        pid, date = scan_id(path)
        out = os.path.join(args.out, f"{pid}_{date}.npz")
        if os.path.exists(out):
            print(f"[{k}/{len(files)}] {pid}_{date}: exists, skipped"); continue
        t0 = time.time()
        try:
            pts, lab = read_scan(path)
            if lab is None:
                print(f"[{k}/{len(files)}] {os.path.basename(path)}: no labels, skipped"); continue
            p, l = upright(pts, lab)
            grid = voxelize(p, l, args.voxel_mm)
        except Exception as e:                                    # one bad file shouldn't stop the batch
            print(f"[{k}/{len(files)}] {os.path.basename(path)}: FAILED ({e})"); continue
        obs_occ, obs_roi = (-1, -1) if args.no_observable else observable_counts(grid)
        np.savez_compressed(out, voxels=grid, species="maize" if pid[0] == "M" else "tomato",
                            plant_id=pid, date=date, voxel_mm=args.voxel_mm,
                            obs_occ=obs_occ, obs_roi=obs_roi)
        h = grid.shape[2] * args.voxel_mm / 10
        print(f"[{k}/{len(files)}] {pid}_{date}: {len(pts):,} pts -> grid {grid.shape}, height {h:.0f} cm, "
              f"stem {int((grid == 1).sum())} / leaf {int((grid == 2).sum())} voxels "
              f"(observable {obs_occ} / {obs_roi}) | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
