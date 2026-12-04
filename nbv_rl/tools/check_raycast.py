"""Compare vectorised sense() with a literal port of the authors' C++ update_grid_inds_in_view."""
import sys, os, yaml, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbv.env import P3DEnv
from nbv.raycast import sense, fov_corners

def sense_reference(known, world, pos, rot, cfg):
    lu, ld, ru = fov_corners(pos, rot, cfg["hfov"], cfg["vfov"], cfg["sensor_range"])
    dx, dy = ru - lu, ld - lu; lx, ly = np.linalg.norm(dx), np.linalg.norm(dy)
    found = [0, 0, 0]
    for xf in np.arange(0, lx, lx / cfg["hrays"]):
        for yf in np.arange(0, ly, ly / cfg["vrays"]):
            end = lu + xf * dx / lx + yf * dy / ly
            d = end - pos; L = np.linalg.norm(d); d = d / L
            frac = 0.0
            while frac < L:
                c = pos + frac * d
                if np.any(c < 0): break                       # treat negatives as outside (see sense())
                x, y, z = c.astype(int)
                if not (0 <= x < world.shape[0] and 0 <= y < world.shape[1] and 0 <= z < world.shape[2]): break
                v = world[x, y, z]
                if known[x, y, z] == 0:
                    known[x, y, z] = v
                    found[{3: 0, 2: 1, 1: 2}[int(v)]] += 1
                if v >= 2: break
                frac += 1
    return tuple(found)

cfg = yaml.safe_load(open("config.yaml"))
env = P3DEnv(cfg["env"], seed=3); env.reset()
rng = np.random.default_rng(0)
for trial in range(3):
    for _ in range(5): env.step(int(rng.integers(10)))
    k1, k2 = env.known.copy(), env.known.copy()
    a = sense(k1, env.world, env.pos, env.rot, env.cfg)
    b = sense_reference(k2, env.world, env.pos, env.rot, env.cfg)
    print("vectorised", a, "| reference", b, "| known maps identical:", np.array_equal(k1, k2))

print("--- from an empty known map ---")
for trial in range(2):
    for _ in range(7): env.step(int(rng.integers(10)))
    k1, k2 = np.zeros_like(env.known), np.zeros_like(env.known)
    a = sense(k1, env.world, env.pos, env.rot, env.cfg)
    b = sense_reference(k2, env.world, env.pos, env.rot, env.cfg)
    print("vectorised (roi, occ, free)", a, "| reference", b, "| voxels that differ:", int((k1 != k2).sum()))
