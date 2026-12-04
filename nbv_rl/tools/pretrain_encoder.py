"""
Supervised pretraining of the observation encoder (the CNN "O-module"), then hand it to RL.

Data  : data/pretrain/*.npz from tools/make_pretrain_data.py (training plants only)
Model : exactly the RL network's O-module (Conv-Conv-FC512-FC256-FC64) + a small head FC 64 -> 10
Target: log(1 + new leaf voxels) for each of the 10 actions  (log: gains range from 0 to thousands)
Loss  : mean squared error

After training, only the O-module weights are saved. `train.py --pretrained data/pretrain/encoder.pt`
copies them into the Q-network before RL starts; RL then fine-tunes them (they are not frozen).

Reported (on held-out files):
  * R^2           : how much of the variation in the gains the model explains (1 = perfect)
  * top-1 accuracy: how often the action with the highest predicted gain is a truly best action
                    (only samples where some action reveals leaves); random guessing ~ 10-20 %

    python tools/pretrain_encoder.py                       # -> data/pretrain/encoder.pt
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nbv.network import NBVQNet


class GainPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.o_module = NBVQNet().o_module          # identical layers to the RL network
        self.head = nn.Linear(64, 10)

    def forward(self, obs):
        return self.head(self.o_module(obs.float()))


def load(files):
    d = [np.load(f) for f in files]
    obs = np.concatenate([x["obs"] for x in d])
    gain = np.concatenate([x["gain_roi"] for x in d]).astype(np.float32)
    return obs, gain


@torch.no_grad()
def evaluate(model, obs, gain, bs=256):
    model.eval()
    pred = np.concatenate([model(torch.as_tensor(obs[i:i + bs])).numpy() for i in range(0, len(obs), bs)])
    y = np.log1p(gain)
    r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    has = gain.max(1) > 0
    best = gain[has] == gain[has].max(1, keepdims=True)                  # several actions can tie
    top1 = best[np.arange(has.sum()), pred[has].argmax(1)].mean() if has.any() else float("nan")
    rand = best.mean() if has.any() else float("nan")                    # chance of a random pick
    model.train()
    return float(r2), float(top1), float(rand), float(((pred - y) ** 2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pretrain")
    ap.add_argument("--out", default=None, help="default: <data>/encoder.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0, help="weight decay (AdamW), fights overfitting")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    files = sorted(glob.glob(os.path.join(args.data, "w*_*.npz")))
    if len(files) < 2:
        sys.exit(f"need at least 2 data files in {args.data} (run tools/make_pretrain_data.py)")
    files = list(rng.permutation(files))
    n_val = max(1, int(round(len(files) * args.val_frac)))
    val_obs, val_gain = load(files[:n_val])                # split by FILE = by episode: no leakage
    tr_obs, tr_gain = load(files[n_val:])
    print(f"train {len(tr_obs)} samples ({len(files) - n_val} files), validation {len(val_obs)} ({n_val} files)")
    print(f"share of samples where some action reveals leaves: {(tr_gain.max(1) > 0).mean():.2f}")

    model = GainPredictor()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    y_tr = torch.as_tensor(np.log1p(tr_gain))
    x_tr = torch.as_tensor(tr_obs)
    history, best = [], (-np.inf, None)
    print("epoch | train MSE | val MSE | val R2 | val top-1 (random)")
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(x_tr))
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            loss = ((model(x_tr[b]) - y_tr[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        r2, top1, rand, vmse = evaluate(model, val_obs, val_gain)
        history.append(dict(epoch=ep, train_mse=tot / len(perm), val_mse=vmse, val_r2=r2, val_top1=top1))
        print(f"{ep:5d} | {tot / len(perm):9.4f} | {vmse:7.4f} | {r2:6.3f} | {top1:.3f} ({rand:.3f})", flush=True)
        score = r2 if np.isfinite(r2) else -1e9
        if best[1] is None or score > best[0]:             # keep the best epoch (early stopping)
            best = (score, {k: v.clone() for k, v in model.o_module.state_dict().items()}, ep, top1, rand)

    out = args.out or os.path.join(args.data, "encoder.pt")
    torch.save({"o_module": best[1], "history": history,
                "best": dict(epoch=best[2], val_r2=best[0], val_top1=best[3], random_top1=best[4])}, out)
    print(f"saved O-module from epoch {best[2]} (val R2 {best[0]:.3f}, top-1 {best[3]:.3f} vs random {best[4]:.3f})"
          f" -> {out}")


if __name__ == "__main__":
    main()
