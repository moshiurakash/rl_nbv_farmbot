"""
"Four-view" baseline = the fixed scanning routine planned for the real FarmBot:
for every plant, take one depth snapshot from each of 4 directions (N, E, S, W), aimed at the plant.

    python tools/four_view.py --config config_farmbot_low.yaml --out results_partb/farmbot_low_fourview \
        --rl results_partb/farmbot_low_lstm.npz

Same scenes as evaluate.py (same seed, same env.reset), so it can be compared PAIRED with the RL agent.
Writes <out>.npz with roi/occ coverage after each snapshot (shape episodes x 4*num_plants), like evaluate.py.

How each view is placed (per plant, plant = its bounding box):
  * horizontal distance d from the plant centre so the whole plant fits the field of view, but at
    least outside the footprint + clearance (the z-bar must not touch the plant)
  * camera height = plant centre + d * tan(--elevation)  (default 30 deg above the plant centre)
  * pan towards the plant, tilt down towards its centre (clipped to the tilt range)
  * below the gantry's lowest reach -> raised to it; if the z-bar would still touch a plant,
    step outward/upward until it is clear
With --rl, also prints how many RL steps were needed to reach the same coverage, and both path lengths.
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbv.common import load_config, make_env, set_seed
from nbv.raycast import sense


def view_pose(env, box, azimuth, elevation_deg):
    cfg = env.cfg
    lo, hi = np.array(box[0], float), np.array(box[1], float)
    centre = (lo + hi) / 2
    half_foot = np.linalg.norm((hi - lo)[:2]) / 2
    clear = cfg.get("gantry_clearance", 0)
    # far enough that the plant fits the vertical and horizontal field of view
    d = max(half_foot + clear + 10,
            0.6 * (hi[2] - lo[2]) / np.tan(np.radians(cfg["vfov"] / 2)),
            0.6 * 2 * half_foot / np.tan(np.radians(cfg["hfov"] / 2)))
    el = np.radians(elevation_deg)
    for _ in range(200):
        pos = centre + np.array([d * np.cos(azimuth), d * np.sin(azimuth), d * np.tan(el)])
        if env.gantry:
            pos[2] = max(pos[2], cfg["gantry_z_min"])                 # too low -> raise to the lowest reach
        pos = np.clip(pos, 0, np.array(env.shape) - 1)
        ok = not (env.gantry and env._gantry_blocked(pos))
        if ok:
            break
        d += 5                                                     # still blocked: move out (and up)
    look = centre - pos
    yaw = np.arctan2(look[1], look[0])
    tilt = np.degrees(np.arctan2(look[2], np.linalg.norm(look[:2])))   # negative = looking down
    if env.gantry:
        lo_t, hi_t = cfg["gantry_tilt_range"]
        tilt = np.clip(tilt, lo_t, hi_t)
    rot = Rotation.from_euler("ZY", [yaw, -np.radians(tilt)])      # same convention as env._place_camera
    return pos, rot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_farmbot_low.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--elevation", type=float, default=30.0, help="view angle above the plant centre (deg)")
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--rl", default=None, help="evaluate.py result of the RL agent on the same config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    env = make_env(cfg, seed=args.seed, max_steps=400, num_plants=4, random_plant_types=False,
                   pheno4d_split=args.split)

    roi, occ, lengths, paths = [], [], [], []
    for ep in range(args.episodes):
        env.reset()                                                 # same scene as evaluate.py episode ep
        env.known[:] = 0                                            # forget the random start view
        found_r = found_o = 0
        r_curve, o_curve, path = [], [], []
        for box in env.boxes:
            for k in range(4):                                      # N, E, S, W
                pos, rot = view_pose(env, box, k * np.pi / 2, args.elevation)
                n_roi, n_occ, _ = sense(env.known, env.world, pos, rot, env.cfg)
                found_r += n_roi; found_o += n_occ
                r_curve.append(found_r / env.obs_roi_total); o_curve.append(found_o / env.obs_occ_total)
                path.append(pos)
        roi.append(r_curve); occ.append(o_curve); paths.append(np.array(path, np.float32))
        lengths.append(np.abs(np.diff(np.array(path), axis=0)).sum())   # gantry: x, y, z axes move separately
        print(f"four-view ep {ep + 1:2d}/{args.episodes}: {len(r_curve)} snapshots, ROI cov {r_curve[-1]:.3f}  "
              f"occ cov {o_curve[-1]:.3f}", flush=True)

    roi, occ = np.array(roi), np.array(occ)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out + ".npz", roi=roi, occ=occ, policy="fourview", num_plants=4,
                        path_len=np.array(lengths), pos=np.stack(paths))   # pos: (episodes, snapshots, 3) voxels
    vox_cm = 0.5                                                    # 5 mm voxels
    print(f"\nfour-view: {roi.shape[1]} snapshots, final ROI coverage {roi[:, -1].mean():.3f} +- "
          f"{roi[:, -1].std():.3f}, occupied {occ[:, -1].mean():.3f}; gantry travel "
          f"{np.mean(lengths) * vox_cm / 100:.1f} m (sum of x+y+z moves)  -> {args.out}.npz")

    if args.rl and os.path.exists(args.rl):
        d = np.load(args.rl)
        rl = d["roi"]
        target = roi[:, -1]
        n = len(target) if len(rl) == len(target) else 0
        steps = [int(np.argmax(rl[i] >= target[i])) + 1 if (rl[i] >= target[i]).any() else None
                 for i in range(n)]
        hit = [s for s in steps if s is not None]
        print(f"RL after {roi.shape[1]} steps: ROI {rl[:, roi.shape[1] - 1].mean():.3f}; RL final "
              f"({rl.shape[1]} steps): {rl[:, -1].mean():.3f}")
        if hit:
            print(f"RL reached the four-view coverage in {len(hit)}/{n} scenes, after a median of "
                  f"{int(np.median(hit))} steps (each step = 1 snapshot, 10 cm or 15 deg move)")


if __name__ == "__main__":
    main()
