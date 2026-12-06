"""
Train and evaluate the PLANT SHAPE PREDICTOR (3D U-Net) on data from tools/shape_data.py.

Input (3 x 40 x 40 x 52 cells of 1 cm): fraction of each cell seen as plant, seen as free, still unknown.
Output: probability that the cell contains plant.  Loss: binary cross-entropy (plant cells weighted
x pos_weight, they are only ~2 % of the crop) + soft Dice (overlap loss, insensitive to the imbalance).

Evaluation on the held-out TEST plants after k views (k = 1, 5, ..., 400), against the true plant cells:
    observed only : cells where the camera has seen plant                  (what a scan gives today)
    dilation      : observed + unknown cells next to observed plant          (simple heuristic baseline)
    U-Net         : observed + unknown/partly seen cells the network predicts as plant
Metrics: IoU (overlap / union), precision (predicted plant that is real), recall (real plant found), F1.
The decision threshold is tuned on the validation episodes (training plants), never on the test set.

    python tools/shape_train.py --epochs 12            # resumable: re-run continues from the checkpoint
    python tools/shape_train.py --eval-only            # just the test table / figure
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ------------------------------------------------------------------ model (shared with the RL env)
from nbv.shape import UNet3D, to_input  # noqa: E402


def augment(x, y):
    """random mirror in x / y and swap of x and y (the plant has no preferred horizontal direction)."""
    if torch.rand(1) < 0.5: x, y = x.flip(2), y.flip(1)
    if torch.rand(1) < 0.5: x, y = x.flip(3), y.flip(2)
    if torch.rand(1) < 0.5: x, y = x.transpose(2, 3), y.transpose(1, 2)
    return x, y


def loss_fn(logit, y, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(pos_weight))
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


@torch.no_grad()
def predict(model, x, bs=8):
    model.eval()
    out = np.concatenate([torch.sigmoid(model(to_input(x[i:i + bs]))).numpy() for i in range(0, len(x), bs)])
    model.train()
    return out


# ------------------------------------------------------------------ metrics
def scores(pred, y):
    """pred, y: bool arrays (N, ...). Totals over all samples -> IoU, precision, recall, F1."""
    tp = (pred & y).sum(); fp = (pred & ~y).sum(); fn = (~pred & y).sum()
    iou = tp / max(tp + fp + fn, 1); prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(iou=iou, precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9))


def methods(x, prob, thr):
    seen_plant = x[:, 0] > 0
    fully_free = x[:, 1] == 8
    unknown = ~seen_plant & ~fully_free
    dil = np.stack([binary_dilation(s) for s in seen_plant]) & unknown
    return {"observed only": seen_plant,
            "dilation (1 cm)": seen_plant | dil,
            "U-Net": seen_plant | ((prob > thr) & ~fully_free)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/shape")
    ap.add_argument("--out", default="runs/shape")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pos-weight", type=float, default=3.0)
    ap.add_argument("--val-episodes", type=int, default=10, help="last N episodes of worker 1 = validation")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    ck = os.path.join(args.out, "checkpoint.pt")

    # data: split by EPISODE (snapshots of one episode are strongly correlated)
    xs, ys, val_mask = [], [], []
    for f in sorted(glob.glob(os.path.join(args.data, "train_w*.npz"))):
        d = np.load(f)
        xs.append(d["x"]); ys.append(d["y"])
        last = d["ep"].max()
        val_mask.append(d["ep"] > last - args.val_episodes if f.endswith("w1.npz") else np.zeros(len(d["ep"]), bool))
    X, Y, V = np.concatenate(xs), np.concatenate(ys), np.concatenate(val_mask)
    Xtr, Ytr, Xva, Yva = X[~V], Y[~V], X[V], Y[V]
    del xs, ys, X, Y
    print(f"train {len(Xtr)} samples, validation {len(Xva)}; plant cells {Ytr.mean():.3%} of the crop")

    model = UNet3D()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    state = dict(epoch=0, history=[], best=None)
    if os.path.exists(ck):
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        state = s["state"]
        print(f"resumed after epoch {state['epoch']}")
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,}")

    while not args.eval_only and state["epoch"] < args.epochs:
        t0, tot, n = time.time(), 0.0, 0
        perm = np.random.default_rng(state["epoch"]).permutation(len(Xtr))
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            x, y = augment(to_input(Xtr[b]), torch.as_tensor(Ytr[b]).float())
            loss = loss_fn(model(x), y, args.pos_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b); n += len(b)
            if (i // args.batch) % 200 == 0:
                print(f"  epoch {state['epoch'] + 1} batch {i // args.batch}/{len(perm) // args.batch} "
                      f"loss {tot / n:.4f} ({time.time() - t0:.0f}s)", flush=True)
        sched.step()
        prob = predict(model, Xva)
        best_thr = max(np.arange(0.2, 0.85, 0.05),
                       key=lambda t: scores(methods(Xva, prob, t)["U-Net"], Yva > 0)["iou"])
        s_val = scores(methods(Xva, prob, best_thr)["U-Net"], Yva > 0)
        state["epoch"] += 1
        state["history"].append(dict(epoch=state["epoch"], loss=tot / n, val_iou=float(s_val["iou"]), thr=float(best_thr)))
        if state["best"] is None or s_val["iou"] > state["best"]["val_iou"]:
            state["best"] = dict(epoch=state["epoch"], val_iou=float(s_val["iou"]), thr=float(best_thr))
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), state=state), ck)
        print(f"epoch {state['epoch']}: loss {tot / n:.4f} | val IoU {s_val['iou']:.3f} (thr {best_thr:.2f}) | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)

    # ---------------------------------------------------------------- test
    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location="cpu"))
    thr = state["best"]["thr"]
    d = np.load(os.path.join(args.data, "test.npz"))
    Xte, Yte, K = d["x"], d["y"] > 0, d["k"]
    prob = predict(model, Xte)
    rows = []
    for k in sorted(set(K)):
        m = K == k
        for name, pred in methods(Xte[m], prob[m], thr).items():
            rows.append(dict(k=int(k), method=name, **{a: float(b) for a, b in scores(pred, Yte[m]).items()}))
    lines = [f"Plant shape prediction on the held-out TEST plants (30 scenes x 4 plants, 1 cm cells); "
             f"U-Net from epoch {state['best']['epoch']}, threshold {thr:.2f} (tuned on validation)", "",
             "| views | method | IoU | precision | recall | F1 |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['k']} | {r['method']} | {r['iou']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    md = "\n".join(lines) + "\n"
    open(os.path.join(args.out, "shape_table.md"), "w").write(md)
    np.save(os.path.join(args.out, "shape_rows.npy"), rows, allow_pickle=True)
    print(md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name in ["observed only", "dilation (1 cm)", "U-Net"]:
        ks = [r["k"] for r in rows if r["method"] == name]
        for ax, met in zip(axes, ["iou", "recall"]):
            ax.plot(ks, [r[met] for r in rows if r["method"] == name], marker="o", label=name)
    for ax, t in zip(axes, ["IoU with the true plant", "recall (share of the plant found)"]):
        ax.set(xscale="log", xlabel="number of views", title=t, ylim=(0, 1)); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "shape_accuracy.png"), dpi=150)
    print("->", os.path.join(args.out, "shape_table.md"), "/ shape_accuracy.png")


if __name__ == "__main__":
    main()
