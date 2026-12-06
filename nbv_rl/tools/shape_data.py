"""
Dataset for PLANT SHAPE PREDICTION (shape completion) from partial scans.

Question: from what the camera has seen so far, can a network predict the plant parts it has NOT seen yet?
If yes, a few views + prediction could give the 3D model that otherwise needs many views, and the
prediction can later guide the RL agent (where is the hidden plant?).

One sample = one plant at one moment of an episode, cropped around the plant and pooled to 1 cm cells
(2 x 2 x 2 voxels of 5 mm):
    x[0] = how many of the 8 voxels are SEEN plant (leaf or stem)        0..8
    x[1] = how many of the 8 voxels are SEEN free space                  0..8
           (8 - x0 - x1 = still unknown)
    y    = 1 if the cell truly contains plant (ground truth)            0/1
The camera moves as the trained RL agent (with some random actions for variety), on the FarmBot
low-reach setup. Training data use the TRAINING plants; the test set uses the held-out test plants and
the same 30 scenes as every other evaluation (seed 12345).

    python tools/shape_data.py --split train --episodes 50 --worker 0      # -> data/shape/train_w0.npz
    python tools/shape_data.py --split test                                # -> data/shape/test.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbv.common import load_config, make_env, set_seed
from nbv.env import N_ACTIONS
from nbv.world import UNKNOWN, FREE

CROP = (80, 80, 104)          # voxels (5 mm): 40 x 40 x 52 cm, holds the largest scaled plant (35 x 35 x 50)
POOL = 2                      # -> 40 x 40 x 52 cells of 1 cm
TRAIN_STEPS = [1, 2, 4, 8, 15, 25, 40, 60, 100, 150, 220, 300]
TEST_STEPS = [1, 5, 10, 25, 50, 100, 200, 400]


def crop_plant(arr, box, fill):
    """Fixed-size crop of a world-sized array, centred on the plant box in x/y, from the soil up."""
    lo, hi = box
    c = (lo[:2] + hi[:2]) // 2
    start = np.array([c[0] - CROP[0] // 2, c[1] - CROP[1] // 2, 0])
    out = np.full(CROP, fill, arr.dtype)
    s = np.maximum(start, 0)
    e = np.minimum(start + np.array(CROP), arr.shape)
    out[tuple(slice(a - b, c_ - b) for a, b, c_ in zip(s, start, e))] = arr[tuple(slice(a, c_) for a, c_ in zip(s, e))]
    return out


def pool(mask):
    X, Y, Z = (n // POOL for n in CROP)
    return mask.reshape(X, POOL, Y, POOL, Z, POOL).sum((1, 3, 5)).astype(np.uint8)


def snapshot(env):
    xs, ys = [], []
    for box in env.boxes:
        known = crop_plant(env.known, box, UNKNOWN)
        world = crop_plant(env.world, box, FREE)
        seen_plant = pool(known >= 2)
        seen_free = pool(known == FREE)
        truth = (pool(world >= 2) > 0).astype(np.uint8)
        xs.append(np.stack([seen_plant, seen_free])); ys.append(truth)
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_farmbot_low.yaml")
    ap.add_argument("--model", default="runs/farmbot_low/model_700.pt")
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--episodes", type=int, default=None, help="default: 50 train / 30 test")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--out", default="data/shape")
    args = ap.parse_args()
    torch.set_num_threads(1)

    cfg = load_config(args.config)
    test = args.split == "test"
    steps = TEST_STEPS if test else TRAIN_STEPS
    n_ep = args.episodes or (30 if test else 50)
    seed = 12345 if test else 777 + 1000 * args.worker
    set_seed(seed)
    env = make_env(cfg, seed=seed, max_steps=max(steps), num_plants=4, pheno4d_split=args.split,
                   random_plant_types=False)
    from nbv.agent import DDQNAgent
    cfg["agent"].update(torch.load(args.model, map_location="cpu").get("arch", {}))
    agent = DDQNAgent(cfg["agent"], N_ACTIONS, "cpu")
    agent.load(args.model)
    agent.net.eval()
    rng = np.random.default_rng(seed)

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "test.npz" if test else f"train_w{args.worker}.npz")
    X, Y, K, E = [], [], [], []
    t0 = time.time()
    for ep in range(n_ep):
        eps = 0.15 if test else float(rng.choice([0.15, 0.5]))
        obs, done = env.reset(), False
        agent.begin_episode(record=False)
        while not done:
            obs, _, done, _ = env.step(agent.act(obs, eps))
            if env.step_count in steps:
                xs, ys = snapshot(env)
                X += xs; Y += ys; K += [env.step_count] * len(xs); E += [ep] * len(xs)
        print(f"{args.split} w{args.worker}: episode {ep + 1}/{n_ep}, {len(X)} samples, "
              f"{(time.time() - t0) / (ep + 1):.0f} s/episode", flush=True)
        if (ep + 1) % 10 == 0 or ep + 1 == n_ep:          # save as we go (cloud machine may restart)
            np.savez_compressed(out, x=np.stack(X), y=np.stack(Y), k=np.array(K), ep=np.array(E))
    print("->", out)


if __name__ == "__main__":
    main()
