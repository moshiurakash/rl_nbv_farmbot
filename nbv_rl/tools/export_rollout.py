"""
Record ONE episode of a policy on the FarmBot simulator, for the ROS 2 / RViz demo (farmbot_nbv package).

    python tools/export_rollout.py --config config_farmbot_low.yaml \
        --model runs/farmbot_low/model_700.pt --out rollouts/farmbot_low_rl.npz
    python tools/export_rollout.py --config config_farmbot_low.yaml --policy greedy --out rollouts/farmbot_low_greedy.npz

The file holds everything RViz needs, in METRES in the bed frame (= ROS base_link, soil surface at z = 0):
  pos, fwd          camera position / viewing direction per step (step 0 = start pose)
  joints            FarmBot joint values per step: x, y, z (down from the top), pan, tilt
  roi_cov, occ_cov  coverage curves
  new_xyz, new_lab, new_step   every voxel the camera discovered (label 2 = stem, 3 = leaf) and when
  gt_roi, gt_occ    the true plant voxels (subsampled), drawn faintly so you can see what is still hidden
Only numpy is needed to read it, so the ROS node does not need PyTorch.

Joint convention (must match farmbot_nbv.urdf): carriage height CARRIAGE_Z above the soil, the camera's optical
centre sits CAM_DROP below the carriage when z = 0, pan = yaw about the vertical, tilt > 0 = looking down.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbv.common import load_config, make_env, set_seed, pick_device
from nbv.env import N_ACTIONS

CARRIAGE_Z = 1.25        # m, must equal the z of the x_axis joint in farmbot_nbv.urdf
CAM_DROP = 0.11          # m, carriage -> camera optical centre at z = 0 (pan + tilt offsets in the URDF)


def camera_to_joints(pos_m, fwd):
    """Inverse kinematics of the gantry + pan-tilt head (closed form: it is a Cartesian robot)."""
    pan = np.arctan2(fwd[1], fwd[0])
    tilt = -np.arcsin(np.clip(fwd[2], -1, 1))         # forward pointing down -> positive tilt
    return np.array([pos_m[0], pos_m[1], CARRIAGE_Z - CAM_DROP - pos_m[2], pan, tilt])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_farmbot_low.yaml")
    ap.add_argument("--policy", choices=["rl", "greedy", "random"], default="rl")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--episode", type=int, default=0, help="which of the evaluation scenes (0 = first)")
    ap.add_argument("--epsilon", type=float, default=0.0, help="random-action rate (0 = the policy only)")
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--gt-max", type=int, default=60000, help="max ground-truth voxels to store per class")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    env = make_env(cfg, seed=args.seed, max_steps=args.steps, num_plants=4, random_plant_types=False,
                   pheno4d_split=args.split)
    if args.policy == "rl":
        import torch
        from nbv.agent import DDQNAgent
        cfg["agent"].update(torch.load(args.model, map_location="cpu").get("arch", {}))
        agent = DDQNAgent(cfg["agent"], N_ACTIONS, pick_device("cpu"))
        agent.load(args.model); agent.net.eval()
    elif args.policy == "greedy":
        from nbv.baselines import GreedyPolicy
        pol = GreedyPolicy(env, args.seed)
    else:
        from nbv.baselines import RandomPolicy
        pol = RandomPolicy(N_ACTIONS, args.seed)

    for _ in range(args.episode + 1):                     # same scene sequence as evaluate.py
        obs = env.reset()
    vox = cfg["env"].get("voxel_m", 0.005)
    print(f"scene: plants {env.plant_names}, camera start {np.round(env.pos * vox, 2)} m")

    def record(prev_known, step):
        changed = np.flatnonzero((env.known != prev_known) & (env.known >= 2))   # 2 = stem, 3 = leaf
        idx = np.column_stack(np.unravel_index(changed, env.shape))
        new_xyz.append(((idx + 0.5) * vox).astype(np.float32))
        new_lab.append(env.known.reshape(-1)[changed].astype(np.uint8))
        new_step.append(np.full(len(changed), step, np.int16))

    new_xyz, new_lab, new_step = [], [], []
    record(np.zeros_like(env.known), 0)                   # what the start view already revealed
    pos, fwd = [env.pos * vox], [env.rot.as_matrix()[:, 0]]
    roi_cov, occ_cov = [env.found_roi / env.obs_roi_total], [env.found_occ / env.obs_occ_total]
    if args.policy == "rl":
        agent.begin_episode(record=False)
    else:
        pol.reset()
    done, t = False, 0
    while not done:
        before = env.known.copy()
        a = agent.act(obs, args.epsilon) if args.policy == "rl" else pol.act(obs)
        obs, _, done, info = env.step(a)
        t += 1
        record(before, t)
        pos.append(env.pos * vox); fwd.append(env.rot.as_matrix()[:, 0])
        roi_cov.append(info["roi_cov"]); occ_cov.append(info["occ_cov"])
        if t % 50 == 0:
            print(f"step {t}: leaf coverage {info['roi_cov']:.3f}, stem {info['occ_cov']:.3f}", flush=True)

    rng = np.random.default_rng(0)
    def gt(label):
        idx = np.argwhere(env.world == label)
        if len(idx) > args.gt_max:
            idx = idx[rng.choice(len(idx), args.gt_max, replace=False)]
        return ((idx + 0.5) * vox).astype(np.float32)

    pos, fwd = np.array(pos), np.array(fwd)
    joints = np.array([camera_to_joints(p, f) for p, f in zip(pos, fwd)])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out, pos=pos.astype(np.float32), fwd=fwd.astype(np.float32), joints=joints.astype(np.float32),
        roi_cov=np.array(roi_cov, np.float32), occ_cov=np.array(occ_cov, np.float32),
        new_xyz=np.concatenate(new_xyz), new_lab=np.concatenate(new_lab), new_step=np.concatenate(new_step),
        gt_roi=gt(3), gt_occ=gt(2), voxel_m=vox, bed=np.array(env.shape) * vox,
        boxes=np.array([[lo, hi] for lo, hi in env.boxes], np.float32) * vox,
        hfov=cfg["env"]["hfov"], vfov=cfg["env"]["vfov"], policy=args.policy,
        plants=np.array(env.plant_names), carriage_z=CARRIAGE_Z, cam_drop=CAM_DROP)
    print(f"{args.policy}: {t} steps, final leaf coverage {roi_cov[-1]:.3f}, stem {occ_cov[-1]:.3f}; "
          f"joint ranges x {joints[:, 0].min():.2f}-{joints[:, 0].max():.2f} m, y {joints[:, 1].min():.2f}-"
          f"{joints[:, 1].max():.2f} m, z {joints[:, 2].min():.2f}-{joints[:, 2].max():.2f} m -> {args.out}")


if __name__ == "__main__":
    main()
