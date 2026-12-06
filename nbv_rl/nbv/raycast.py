"""
The two ray-casting routines of the paper, vectorised with NumPy.

1. `sense()`            -- simulates the RGB-D camera: which voxels become known after a view.
                           (original: C++ `update_grid_inds_in_view`)
2. `observation_map()`  -- builds the network input m_t from the robot's *known* map.
                           (original: C++ `count_*_layer5`)

Camera frame convention (same as the original code)
---------------------------------------------------
The camera orientation is a scipy `Rotation` R. Its matrix columns are the camera axes in
world coordinates:
    R[:, 0] = forward (viewing direction)
    R[:, 1] = left
    R[:, 2] = up
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .world import UNKNOWN, FREE, OCC, ROI


# ----------------------------------------------------------------------------------------------
# 1. Camera simulation
# ----------------------------------------------------------------------------------------------
def fov_corners(pos, rot, hfov, vfov, max_range):
    """Far-plane corners of the camera frustum (left_up, left_down, right_up) in world coords."""
    fwd, left, up = rot.as_matrix().T
    rh, rv = np.radians(hfov / 2), np.radians(vfov / 2)

    def corner(sh, sv):  # rotate the forward axis sideways (about up) and up/down (about left)
        r = Rotation.from_rotvec(sh * rh * up) * Rotation.from_rotvec(sv * rv * left)
        return pos + r.apply(fwd) * max_range

    left_up = corner(+1, -1)
    left_down = corner(+1, +1)
    right_up = corner(-1, -1)
    return left_up, left_down, right_up


def visible_voxels(blocking, pos, rot, cfg):
    """
    Cast hrays x vrays rays from the camera towards a grid of points on the far rectangle.
    Walk each ray in 1-voxel steps; a ray stops at the first voxel of `blocking` that is
    occupied/ROI (occlusion). Returns the flat indices of every voxel the rays reach
    (with repeats: neighbouring rays share voxels).
    """
    lu, ld, ru = fov_corners(pos, rot, cfg["hfov"], cfg["vfov"], cfg["sensor_range"])
    dx, dy = ru - lu, ld - lu
    lx, ly = np.linalg.norm(dx), np.linalg.norm(dy)
    xs = np.arange(0, lx, lx / cfg["hrays"])                     # positions along the far rectangle
    ys = np.arange(0, ly, ly / cfg["vrays"])
    ends = lu + xs[:, None, None] * (dx / lx) + ys[None, :, None] * (dy / ly)
    ends = ends.reshape(-1, 3)                                   # (R, 3) ray end points

    vec = ends - pos
    length = np.linalg.norm(vec, axis=1)                         # (R,)
    dirs = (vec / length[:, None]).astype(np.float32)
    steps = np.arange(int(np.ceil(length.max())), dtype=np.float32)   # 0, 1, 2, ... voxels
    pts = np.asarray(pos, np.float32)[None, None, :] + steps[None, :, None] * dirs[:, None, :]  # (R, S, 3)
    idx = pts.astype(np.int32)                                   # truncate like C's (int) cast
    idx[pts < 0] = -1                                            # C truncates -0.5 to 0; we treat it as outside

    shape = np.array(blocking.shape, dtype=np.int32)
    inside = np.all((idx >= 0) & (idx < shape), axis=2) & (steps[None, :] < length[:, None])
    inside = np.logical_and.accumulate(inside, axis=1)           # once a ray leaves, it stays out

    flat_all = (idx[..., 0] * shape[1] + idx[..., 1]) * shape[2] + idx[..., 2]
    vals = np.where(inside, blocking.reshape(-1)[np.where(inside, flat_all, 0)], 0)
    hit = (vals >= OCC) & inside
    # a voxel is visible if it is inside and no obstacle came *before* it on the ray
    blocked_before = (np.cumsum(hit, axis=1) - hit) > 0
    visible = inside & ~blocked_before
    min_range = cfg.get("min_range", 0)                          # depth cameras can't measure very close
    if min_range > 0:                                            # surfaces (they still block the view)
        visible &= steps[None, :] >= min_range
    return flat_all[visible]


def sense(known, world, pos, rot, cfg):
    """
    Simulate one RGB-D view: every voxel the camera can see (occlusion from the TRUE world)
    becomes known.  `known` is updated in place.
    Returns the number of *newly* discovered ROI, OCC and FREE voxels (used in the reward).
    """
    flat = visible_voxels(world, pos, rot, cfg)
    kflat, wflat = known.reshape(-1), world.reshape(-1)
    new = np.unique(flat[kflat[flat] == UNKNOWN])                # many rays share voxels -> dedupe
    labels = wflat[new]
    kflat[new] = labels                                          # reveal ground truth
    return int((labels == ROI).sum()), int((labels == OCC).sum()), int((labels == FREE).sum())


def peek_gain(known, world, pos, rot, cfg):
    """Like sense(), but only COUNTS what a view would reveal; `known` is not changed.
    Uses the true world, so this is an oracle (used to make supervised training labels)."""
    flat = visible_voxels(world, pos, rot, cfg)
    kflat, wflat = known.reshape(-1), world.reshape(-1)
    labels = wflat[np.unique(flat[kflat[flat] == UNKNOWN])]
    return int((labels == ROI).sum()), int((labels == OCC).sum())


def unknown_in_view(known, pos, rot, cfg):
    """Classic volumetric information gain: how many UNKNOWN voxels a view would look at,
    using only the robot's own map (rays stop at known obstacles, pass through unknown space).
    No ground truth is used, so a planner built on this is fair (the greedy baseline)."""
    flat = visible_voxels(known, pos, rot, cfg)
    kflat = known.reshape(-1)
    return int(np.unique(flat[kflat[flat] == UNKNOWN]).size)


# ----------------------------------------------------------------------------------------------
# 2. Observation map (network input)
# ----------------------------------------------------------------------------------------------
def make_obs_directions(cfg):
    """
    Unit ray directions in the *camera* frame, shape (W=36, H=18, 3).
    Direction (i, j) = yaw_i about camera-up applied after pitch_j about camera-left on 'forward'.
    (In the original, linspace includes both -180 and +180, so the first and last column coincide.)
    """
    h = np.radians(np.linspace(*cfg["obs_h_range"], cfg["obs_h_steps"]))
    v = np.radians(np.linspace(*cfg["obs_v_range"], cfg["obs_v_steps"]))
    dirs = np.zeros((len(h), len(v), 3))
    for i, a in enumerate(h):
        for j, b in enumerate(v):
            r = Rotation.from_rotvec([0, 0, a]) * Rotation.from_rotvec([0, b, 0])
            dirs[i, j] = r.apply([1.0, 0.0, 0.0])
    return dirs


def observation_map(known, pos, rot, local_dirs, cfg, classes=(UNKNOWN, FREE, OCC, ROI)):
    """
    Egocentric encoding of the known map (paper Fig. 4).

    From the camera, cast W x H rays up to `obs_distance`, split each ray into |D| depth segments,
    and count how many UNKNOWN / FREE / OCC / ROI voxels each segment passes (no occlusion here:
    it is a summary of the map, not a sensor).

    Returns uint8 array (4*|D|, W, H) = (20, 36, 18), channel order
        [unknown d0..d4, free d0..d4, occupied d0..d4, roi d0..d4]
    `classes` picks other labels to count (used for the predicted-plant channels, see nbv/shape.py).
    """
    W, H, _ = local_dirs.shape
    D, dist = cfg["obs_layers"], cfg["obs_distance"]
    dirs = rot.apply(local_dirs.reshape(-1, 3))                  # camera frame -> world frame
    steps = np.arange(dist, dtype=np.float32)
    pts = pos[None, None, :] + steps[None, :, None] * dirs[:, None, :]   # (W*H, dist, 3)
    idx = pts.astype(np.int64)
    inside = np.all((idx >= 0) & (idx < np.array(known.shape)), axis=2)
    safe = np.where(inside[..., None], idx, 0)
    vals = np.where(inside, known[safe[..., 0], safe[..., 1], safe[..., 2]], -1)   # -1 = outside world
    vals = vals.reshape(W, H, D, dist // D)
    maps = [(vals == c).sum(axis=3) for c in classes]                       # each (W, H, D)
    obs = np.concatenate([m.transpose(2, 0, 1) for m in maps], axis=0)    # (4D, W, H)
    return obs.astype(np.uint8)
