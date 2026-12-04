import os
import random
import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    with open(path or os.path.join(ROOT, "config.yaml")) as f:
        return yaml.safe_load(f)


def make_env(cfg, seed=None, **overrides):
    from .env import P3DEnv
    env_cfg = dict(cfg["env"], **overrides)
    env = P3DEnv(env_cfg, seed=seed)
    env.reward_w = cfg["reward"]
    return env


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def pick_device(name):
    if name != "auto":
        return name
    # The network is small and runs one step at a time while acting, so CPU is usually
    # as fast as Apple's MPS here. Pass --device mps to try the GPU.
    return "cuda" if torch.cuda.is_available() else "cpu"
