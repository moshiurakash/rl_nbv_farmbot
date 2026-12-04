"""
Train the DRL next-best-view policy in the P3D environment.

    python train.py --out runs/main                 # full run (config.yaml: 1000 episodes)
    python train.py --out runs/smoke --episodes 3 --max-steps 20 --start-episodes 1   # quick test
    python train.py --config config_pheno4d.yaml --memory gru --out runs/p4d_gru     # other memory
    python train.py --config config_pheno4d.yaml --agents 3 --episodes 234 --out runs/p4d_multi3
    python train.py --config config_pheno4d.yaml --pretrained data/pretrain/encoder.pt --out runs/p4d_pre

Writes   runs/<out>/log.csv          one row per episode (train + periodic greedy test)
         runs/<out>/model_<ep>.pt    checkpoints
"""
import argparse
import csv
import os
import time
import warnings

import torch

from nbv.common import load_config, make_env, set_seed, pick_device
from nbv.agent import DDQNAgent
from nbv.env import N_ACTIONS
from nbv.multi import MultiCameraEnv


def run_episode(env, agent, eps_fn, learn):
    obs = env.reset()
    agent.begin_episode(record=learn)
    total, done, info = 0.0, False, {}
    while not done:
        a = agent.act(obs, eps_fn())
        obs, r, done, info = env.step(a)
        if learn:
            agent.observe(a, r, done, obs)
        total += r
    return total, info


def run_multi_episode(menv, agent, eps_fn):
    """K cameras take turns in one scene; each has its own LSTM memory, all share the network."""
    menv.reset()
    contexts = []
    for _ in range(menv.k):
        agent.begin_episode(record=True)
        contexts.append(agent.get_context())
    total, done, info = 0.0, False, {}
    while not done:
        final_round = menv.round == menv.max_rounds - 1        # every camera's last move ends its episode
        for i in range(menv.k):
            agent.set_context(contexts[i])
            a = agent.act(menv.obs(i), eps_fn())
            r, done, info = menv.step(i, a)
            agent.observe(a, r, final_round, menv.obs(i) if final_round else None)
            contexts[i] = agent.get_context()
            total += r
    return total, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--config", default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--start-episodes", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--resume", default=None, help="checkpoint .pt to continue from")
    ap.add_argument("--memory", choices=["lstm", "gru", "stack", "transformer", "none"], default=None,
                    help="T-Module memory (overrides config): lstm = paper, gru, stack = frame stacking, "
                         "transformer = attention over the last N moves, none = no memory")
    ap.add_argument("--agents", type=int, default=1,
                    help="number of cameras exploring each training scene together (shared map + policy)")
    ap.add_argument("--pretrained", default=None,
                    help="encoder.pt from tools/pretrain_encoder.py: start the CNN from supervised weights")
    ap.add_argument("--stack-len", type=int, default=None, help="number of past moves N (memory=stack or transformer)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="Detected call of")  # harmless before 1st update

    cfg = load_config(args.config)
    if args.max_steps: cfg["env"]["max_steps"] = args.max_steps
    if args.start_episodes is not None: cfg["agent"]["replay_start_episodes"] = args.start_episodes
    n_episodes = args.episodes or cfg["train"]["num_episodes"]
    if args.threads: torch.set_num_threads(args.threads)
    if args.memory: cfg["agent"]["memory"] = args.memory
    if args.stack_len: cfg["agent"]["stack_len"] = args.stack_len
    if args.resume:                                          # a resumed run must keep its original memory type
        cfg["agent"].update(torch.load(args.resume, map_location="cpu").get("arch", {}))
    set_seed(cfg["train"]["seed"])
    os.makedirs(args.out, exist_ok=True)

    env = make_env(cfg, seed=cfg["train"]["seed"])
    test_env = make_env(cfg, seed=cfg["train"]["seed"] + 1)
    agent = DDQNAgent(cfg["agent"], N_ACTIONS, pick_device(args.device), cfg["train"]["seed"])
    if args.pretrained and not args.resume:
        agent.load_pretrained_encoder(args.pretrained)
        print(f"CNN encoder initialised from {args.pretrained} (fine-tuned by RL)")
    menv = MultiCameraEnv(env, args.agents) if args.agents > 1 else None
    start_ep = 0
    if args.resume:
        agent.load(args.resume)
        start_ep = int(os.path.basename(args.resume).split("_")[1].split(".")[0])
        for _ in range(start_ep * args.agents):              # put the lr schedule back where it was
            agent.sched.step()
        print(f"resumed from {args.resume} (episode {start_ep}); note: replay buffer starts empty")
    print(f"device={agent.device}  memory={agent.memory}  cameras={args.agents}  episodes={n_episodes}  "
          f"steps/episode={cfg['env']['max_steps']}")
    wall0 = time.time()

    log_path = os.path.join(args.out, "log.csv")
    new_file = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["episode", "phase", "return", "roi_cov", "occ_cov", "epsilon", "loss", "lr", "seconds",
                        "env_steps", "wall_min"])
        for ep in range(start_ep + 1, n_episodes + 1):
            t0 = time.time()
            if menv:
                ret, info = run_multi_episode(menv, agent, agent.epsilon)
            else:
                ret, info = run_episode(env, agent, agent.epsilon, learn=True)
            for _ in range(args.agents):
                agent.sched.step()                               # lr schedule counts camera-episodes
            lr = agent.opt.param_groups[0]["lr"]
            row = [ep, "train", round(ret), round(info["roi_cov"], 4), round(info["occ_cov"], 4),
                   round(agent.epsilon(), 3), round(agent.last_loss, 4), lr, round(time.time() - t0, 1),
                   agent.total_steps, round((time.time() - wall0) / 60, 2)]
            w.writerow(row); f.flush()
            print("ep {:5d} | return {:>9.0f} | ROI cov {:.3f} | occ cov {:.3f} | eps {:.2f} | loss {:.3f} | {:.0f}s"
                  .format(ep, ret, info["roi_cov"], info["occ_cov"], agent.epsilon(), agent.last_loss, row[8]),
                  flush=True)

            if ep % cfg["train"]["eval_every"] == 0:                # one greedy test episode
                t0 = time.time()
                ret, info = run_episode(test_env, agent, lambda: 0.0, learn=False)
                w.writerow([ep, "test", round(ret), round(info["roi_cov"], 4), round(info["occ_cov"], 4),
                            0.0, "", lr, round(time.time() - t0, 1), agent.total_steps,
                            round((time.time() - wall0) / 60, 2)]); f.flush()
                print(f"   test   | return {ret:>9.0f} | ROI cov {info['roi_cov']:.3f} | occ cov {info['occ_cov']:.3f}")
            if ep % cfg["train"]["save_every"] == 0 or ep == n_episodes:
                agent.save(os.path.join(args.out, f"model_{ep}.pt"))


if __name__ == "__main__":
    main()
