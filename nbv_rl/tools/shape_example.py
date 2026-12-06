"""Figure: one held-out test plant after K views - seen, seen + U-Net prediction, truth.
Picks the plant with the MEDIAN completed IoU among the 12 largest test plants (typical, not the best)."""
import sys, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shape_train import predict, scores
from nbv.shape import UNet3D
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

K_VIEWS = int(sys.argv[1]) if len(sys.argv) > 1 else 25
m = UNet3D(); m.load_state_dict(torch.load("runs/shape/best.pt", map_location="cpu"))
d = np.load("data/shape/test.npz"); X, Y, K = d["x"], d["y"] > 0, d["k"]
idx = np.flatnonzero(K == K_VIEWS); big = idx[np.argsort(Y[idx].sum((1, 2, 3)))[-12:]]
P = predict(m, X[big])
ious = [scores((X[i, 0] > 0) | ((P[j] > 0.5) & (X[i, 1] < 8)), Y[i])["iou"] for j, i in enumerate(big)]
j = int(np.argsort(ious)[len(ious) // 2]); i = big[j]
seen = X[i, 0] > 0; pred_only = (P[j] > 0.5) & (X[i, 1] < 8) & ~seen; truth = Y[i]
fig = plt.figure(figsize=(13, 5))
def sc(ax, mask, c, a=0.8):
    p = np.argwhere(mask); ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=2, c=c, alpha=a, linewidths=0)
titles = [f"seen after {K_VIEWS} views (IoU {scores(seen, truth)['iou']:.2f})",
          f"seen + U-Net prediction in orange (IoU {scores(seen | pred_only, truth)['iou']:.2f})", "true plant"]
for n, t in enumerate(titles):
    ax = fig.add_subplot(1, 3, n + 1, projection="3d")
    if n < 2: sc(ax, seen, "#2e8b57")
    if n == 1: sc(ax, pred_only, "#e8822a")
    if n == 2: sc(ax, truth, "#555555", 0.5)
    ax.set_title(t, fontsize=11, pad=0)
    ax.set_xlim(0, 40); ax.set_ylim(0, 40); ax.set_zlim(0, 52); ax.set_box_aspect((40, 40, 52))
    ax.view_init(18, -60); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
fig.text(0.5, 0.96, "Plant shape prediction on a held-out test plant (typical case, 1 cm cells)",
         ha="center", fontsize=13)
fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0)
fig.savefig("runs/shape/shape_example.png", dpi=150); print("ok")
