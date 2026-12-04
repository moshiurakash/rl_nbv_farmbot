"""
Make the SUPERVISED dataset for pretraining the observation encoder (CNN) on Pheno4D.

Idea: before RL, teach the CNN to read the observation map by solving a related, labelled task:
    input  : the observation map m_t (20 x 36 x 18) the agent sees at some moment
    target : for each of the 10 actions, how many NEW leaf (ROI) voxels that action would reveal
This is exactly the "where is the unseen plant?" knowledge the Q-network needs, but learned from
labels (cheap, stable regression) instead of from rewards (slow, noisy RL).

How the samples are collected: run episodes on the TRAINING plants only. The camera moves with a
mix of random actions and the oracle-best action (so we see both fresh and well-explored maps).
Every `--every` steps we save (m_t, delta_s_t, gains for all 10 actions). The gains come from the
true world, so they are exact labels; this oracle is only used to make labels, never at test time.

    python tools/make_pretrain_data.py --config config_pheno4d.yaml --episodes 60 --worker 0
    python tools/make_pretrain_data.py --config config_pheno4d.yaml --episodes 60 --worker 1   # 2nd core
Writes data/pretrain/w<worker>_<chunk>.npz
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbv.common import load_config, make_env
from nbv.env import N_ACTIONS
from nbv.raycast import peek_gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_pheno4d.yaml")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=3, help="save a sample every N steps")
    ap.add_argument("--p-oracle", type=float, default=0.5, help="share of steps that take the best action")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--out", default="data/pretrain")
    ap.add_argument("--chunk", type=int, default=5, help="episodes per output file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    env = make_env(cfg, seed=1000 + args.worker, pheno4d_split="train", max_steps=args.steps)
    rng = np.random.default_rng(2000 + args.worker)
    os.makedirs(args.out, exist_ok=True)
    buf = {k: [] for k in ("obs", "move", "gain_roi", "gain_occ")}
    t0, n_saved = time.time(), 0

    for ep in range(1, args.episodes + 1):
        obs, done = env.reset(), False
        while not done:
            take_sample = env.step_count % args.every == 0
            use_oracle = rng.random() < args.p_oracle
            if take_sample or use_oracle:
                gains = np.zeros((N_ACTIONS, 2), np.int32)
                for a in range(N_ACTIONS):                      # what would each action reveal?
                    pos, rot, *_ = env.next_pose(a)
                    gains[a] = peek_gain(env.known, env.world, pos, rot, env.cfg)
                if take_sample:
                    buf["obs"].append(obs[0]); buf["move"].append(obs[1])
                    buf["gain_roi"].append(gains[:, 0]); buf["gain_occ"].append(gains[:, 1])
            if use_oracle and gains[:, 0].max() > 0:
                a = int(rng.choice(np.flatnonzero(gains[:, 0] == gains[:, 0].max())))
            else:
                a = int(rng.integers(N_ACTIONS))
            obs, _, done, _ = env.step(a)

        if ep % args.chunk == 0 or ep == args.episodes:
            path = os.path.join(args.out, f"w{args.worker}_{ep:04d}.npz")
            np.savez_compressed(path, obs=np.stack(buf["obs"]).astype(np.uint8),
                                move=np.stack(buf["move"]).astype(np.float32),
                                gain_roi=np.stack(buf["gain_roi"]), gain_occ=np.stack(buf["gain_occ"]))
            n_saved += len(buf["obs"])
            buf = {k: [] for k in buf}
            print(f"worker {args.worker}: episode {ep}/{args.episodes}, {n_saved} samples, "
                  f"{(time.time() - t0) / ep:.0f} s/episode -> {path}", flush=True)


if __name__ == "__main__":
    main()
