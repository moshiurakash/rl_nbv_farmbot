"""
World construction: load plant voxel models and place them on the ground.

Voxel labels used everywhere in this project
-------------------------------------------
In the plant files:   0 = air, 1 = leaf/stem (occupied), 2 = fruit (ROI)
In the world maps we add 1 so that 0 can mean "unknown":
    0 = UNKNOWN   (only appears in the robot's *known* map)
    1 = FREE
    2 = OCCUPIED  (leaves, stems)
    3 = ROI       (fruit)
"""
import os
import numpy as np

UNKNOWN, FREE, OCC, ROI = 0, 1, 2, 3

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "plants")


def load_plants(plant_types):
    """Load each plant as a uint8 array of shape (X, Y, Z) with labels 0/1/2."""
    plants = {}
    for name in plant_types:
        vox = np.load(os.path.join(DATA_DIR, name + ".npz"))["voxels"]
        plants[name] = trim_zeros(vox)
    return plants


def trim_zeros(arr):
    """Crop the empty border so the bounding box hugs the plant."""
    nz = np.nonzero(arr)
    return arr[tuple(slice(i.min(), i.max() + 1) for i in nz)]


def random_augment(plant, rng):
    """Random 90-degree rotation / mirror about the vertical axis so every episode looks different."""
    if rng.random() > 0.5:
        plant = np.transpose(plant, (1, 0, 2))
    if rng.random() > 0.5:
        plant = np.flip(plant, 1)
    if rng.random() > 0.5:
        plant = np.flip(plant, 0)
    return plant


def build_world(shape, plants, rng, min_dist=50, margin=(30, 30)):
    """
    Place the given plant arrays at random (x, y) on the ground (z = 0).

    Returns
        world  : int8 array (X, Y, Z) with labels FREE/OCC/ROI
        boxes  : list of (lower, upper) integer corners of each plant's bounding box.
                 The camera is not allowed inside these boxes (simple collision model).
    """
    world = np.zeros(shape, dtype=np.int8)
    boxes, corners = [], []
    for plant in plants:
        plant = random_augment(plant, rng)
        px, py, pz = plant.shape
        max_x, max_y = shape[0] - px, shape[1] - py
        # sample a location far enough from the plants placed before (max 1000 tries, like the original)
        for _ in range(1000):
            x = int(rng.integers(margin[0], max_x - margin[0] + 1))
            y = int(rng.integers(margin[1], max_y - margin[1] + 1))
            if all(np.hypot(x - cx, y - cy) >= min_dist for cx, cy in corners):
                break
        corners.append((x, y))
        region = world[x:x + px, y:y + py, 0:pz]
        np.maximum(region, plant, out=region)          # merge (fruit label wins over leaf)
        boxes.append((np.array([x, y, 0]), np.array([x + px, y + py, pz])))
    world += 1                                          # 0/1/2 -> FREE/OCC/ROI
    return world, boxes


def inside_any_box(point, boxes):
    return any(np.all(lo <= point) and np.all(point <= hi) for lo, hi in boxes)


def load_pheno4d(folder, plant_ids, max_height=None, min_leaf=0):
    """
    Load voxelized Pheno4D scans (made by tools/convert_pheno4d.py) for the given plants.
    plant_ids: e.g. ["M01", "T03"]  -> every scan day of those plants is loaded.
    Returns  plants: {"M01_0313": voxel grid (0 air / 1 stem / 2 leaf)},
             observable: {"M01_0313": (n_visible_stem, n_visible_leaf)}
    """
    import glob
    if not os.path.isabs(folder):
        folder = os.path.join(os.path.dirname(DATA_DIR), os.path.basename(folder.rstrip("/")))  # data/<folder>
    plants, observable = {}, {}
    for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        name = os.path.basename(path)[:-4]
        if name.split("_")[0] not in plant_ids:
            continue
        d = np.load(path)
        vox = trim_zeros(d["voxels"])
        if max_height and vox.shape[2] >= max_height:
            print(f"warning: {name} is taller than the world ({vox.shape[2]} voxels), skipped")
            continue
        if (vox == 2).sum() < min_leaf:                       # tiny seedling: almost nothing to find
            continue
        plants[name] = vox
        n_stem, n_leaf = int((vox == 1).sum()), int((vox == 2).sum())
        o_stem, o_leaf = int(d["obs_occ"]), int(d["obs_roi"])
        observable[name] = (o_stem if o_stem >= 0 else n_stem, o_leaf if o_leaf >= 0 else n_leaf)
    if not plants:
        raise FileNotFoundError(f"No converted Pheno4D plants for {plant_ids} in {folder}. "
                                "Run tools/convert_pheno4d.py first.")
    return plants, observable
