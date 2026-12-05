"""
Evaluate a policy the way the paper does (Sec. V-B-1): 30 episodes x 400 steps, record the
coverage of observable ROI / occupied cells after every step.

    python evaluate.py --policy rl --model runs/main/model_700.pt --out results/rl_4plants
    python evaluate.py --policy random    --out results/random_4plants
    python evaluate.py --policy perimeter --out results/perimeter_4plants
    python evaluate.py --policy greedy --config config_pheno4d.yaml --out results_pheno4d/greedy_4plants
    python evaluate.py --policy rl --model ... --num-plants 8 --out results/rl_8plants   # Table I

RL is run epsilon-greedy with eps = 0.15 and a random start pose (as in the paper);
random/perimeter start in the corner (1, 1, mid-height), as in the authors' scripts;
greedy (a map-based planner like RL) starts from the same random poses as RL.
"""
import argparse
import os
import numpy as np

from nbv.common import load_config, make_env, set_seed, pick_device
from nbv.env import N_ACTIONS
from nbv.baselines import RandomPolicy, PerimeterPolicy, GreedyPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["rl", "random", "perimeter", "greedy"], required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--num-plants", type=int, default=4)
    ap.add_argument("--epsilon", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--config", default=None, help="e.g. config_pheno4d.yaml (default: config.yaml)")
    ap.add_argument("--split", choices=["train", "test"], default="test",
                    help="Pheno4D only: evaluate on held-out test plants (default) or training plants")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    overrides = dict(max_steps=args.max_steps, num_plants=args.num_plants,
                     random_plant_types=(args.num_plants != 4))   # Table I: sample N plant models
    if args.policy in ("random", "perimeter"):
        overrides["randomize_camera"] = False
    if cfg["env"].get("plant_source") == "pheno4d":
        overrides["pheno4d_split"] = args.split
        overrides["random_plant_types"] = False         # Pheno4D always samples random scans
        print(f"Pheno4D: evaluating on {args.split} plants {cfg['env']['pheno4d_splits'][args.split]}")
    env = make_env(cfg, seed=args.seed, **overrides)

    if args.policy == "rl":
        from nbv.agent import DDQNAgent
        import torch
        cfg["agent"].update(torch.load(args.model, map_location="cpu").get("arch", {}))   # same memory type as trained
        agent = DDQNAgent(cfg["agent"], N_ACTIONS, pick_device(args.device))
        print(f"model {args.model}: memory = {agent.memory}")
        agent.load(args.model)
        agent.net.eval()
    elif args.policy == "greedy":
        pol = GreedyPolicy(env, args.seed)
    else:
        pol = RandomPolicy(N_ACTIONS, args.seed) if args.policy == "random" else \
            PerimeterPolicy(cfg["env"]["world_shape"], cfg["env"]["move_step"], args.seed)

    roi, occ, paths = [], [], []
    for ep in range(args.episodes):
        obs = env.reset()
        if args.policy == "rl":
            agent.begin_episode(record=False)
        else:
            pol.reset()
        r_curve, o_curve, done = [], [], False
        while not done:
            a = agent.act(obs, args.epsilon) if args.policy == "rl" else pol.act(obs)
            obs, _, done, info = env.step(a)
            r_curve.append(info["roi_cov"]); o_curve.append(info["occ_cov"])
        roi.append(r_curve); occ.append(o_curve)
        paths.append(dict(pos=np.array(env.path), dirs=np.array(env.dirs), quats=np.array(env.quats),
                          boxes=np.array(env.boxes),
                          world_roi=np.argwhere(env.world == 3)[::20], world_occ=np.argwhere(env.world == 2)[::20]))
        print(f"{args.policy} ep {ep + 1:2d}/{args.episodes}: ROI cov {r_curve[-1]:.3f}  occ cov {o_curve[-1]:.3f}",
              flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    roi, occ = np.array(roi), np.array(occ)
    # camera positions of EVERY episode (voxels), for travel-distance / gantry-time analysis (tools/travel.py)
    n = min(len(p["pos"]) for p in paths)
    pos = np.stack([np.asarray(p["pos"], np.float32)[:n] for p in paths])
    np.savez_compressed(args.out + ".npz", roi=roi, occ=occ, policy=args.policy, num_plants=args.num_plants,
                        pos=pos, epsilon=args.epsilon if args.policy == "rl" else 0.0)
    np.save(args.out + "_trajectory.npy", paths[0], allow_pickle=True)
    print(f"\n{args.policy}: final ROI coverage {roi[:, -1].mean():.3f} +- {roi[:, -1].std():.3f}, "
          f"occupied {occ[:, -1].mean():.3f} +- {occ[:, -1].std():.3f}  -> {args.out}.npz")


if __name__ == "__main__":
    main()
