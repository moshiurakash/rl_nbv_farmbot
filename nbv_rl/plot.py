"""
Make the paper's figures from evaluate.py outputs.

    python plot.py --results results --log runs/main/log.csv

Produces (in --results):
    fig6_coverage.png      Fig. 6: ROI and occupied coverage vs step, RL vs random vs perimeter
    fig7a_trajectory.png   Fig. 7a: one RL camera path around the plants
    table1.txt             Table I: final ROI coverage for 2/4/6/8 plants
    training_curve.png     learning progress from log.csv
"""
import argparse
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = {"rl": (0.73, 0.85), "random": (0.22, 0.35), "perimeter": (0.40, 0.55)}   # Fig. 6 at step 400
COLORS = {"rl": "#2a6fdb", "perimeter": "#e08a1e", "random": "#8a8a8a"}


def fig6(res):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for pol in ["rl", "perimeter", "random"]:
        p = os.path.join(res, f"{pol}_4plants.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        for ax, key, k in zip(axes, ["roi", "occ"], [0, 1]):
            m, s = d[key].mean(0), d[key].std(0)
            x = np.arange(1, len(m) + 1)
            ax.plot(x, m, color=COLORS[pol], label=f"{pol} (ours {m[-1]:.2f}, paper {PAPER[pol][k]:.2f})")
            ax.fill_between(x, m - s, m + s, color=COLORS[pol], alpha=0.15)
    for ax, t in zip(axes, ["(a) Coverage rate of ROI cells", "(b) Coverage rate of occupied cells"]):
        ax.set_title(t); ax.set_xlabel("time step"); ax.set_ylabel("coverage of observable cells")
        ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(res, "fig6_coverage.png"), dpi=150)


def fig7a(res):
    p = os.path.join(res, "rl_4plants_trajectory.npy")
    if not os.path.exists(p):
        return
    t = np.load(p, allow_pickle=True).item()
    fig = plt.figure(figsize=(6, 5)); ax = fig.add_subplot(projection="3d")
    ax.scatter(*t["world_occ"].T, s=0.3, c="green", alpha=0.3)
    ax.scatter(*t["world_roi"].T, s=1, c="red")
    pos, dirs = t["pos"], t["dirs"]
    ax.scatter(*pos.T, c=np.linspace(0, 1, len(pos)), cmap="Reds", s=4)
    ax.plot(*pos.T, color="k", lw=0.4, alpha=0.5)
    for p_, d_ in zip(pos[::3], dirs[::3]):
        ax.plot(*np.stack([p_, p_ + 15 * d_]).T, color="tab:blue", lw=0.6)
    ax.set_xlim(0, 400); ax.set_ylim(0, 400); ax.set_zlim(0, 150)
    ax.set_title("Camera path of the learned policy (white -> red)")
    fig.tight_layout(); fig.savefig(os.path.join(res, "fig7a_trajectory.png"), dpi=150)


def table1(res):
    paper = {2: 0.745, 4: 0.726, 6: 0.722, 8: 0.675}
    lines = ["plants | ROI coverage (ours) | paper"]
    for n in [2, 4, 6, 8]:
        p = os.path.join(res, f"rl_{n}plants.npz")
        if os.path.exists(p):
            v = np.load(p)["roi"][:, -1]
            lines.append(f"{n:6d} | {v.mean():.3f} +- {v.std():.3f}      | {paper[n]:.3f}")
    txt = "\n".join(lines); print(txt)
    open(os.path.join(res, "table1.txt"), "w").write(txt + "\n")


def training_curve(log, res):
    if not log or not os.path.exists(log):
        return
    rows = list(csv.DictReader(open(log)))
    tr = [r for r in rows if r["phase"] == "train"]; te = [r for r in rows if r["phase"] == "test"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ep = np.array([int(r["episode"]) for r in tr])
    roi = np.array([float(r["roi_cov"]) for r in tr])
    k = max(1, min(20, len(roi)))
    ax[0].plot(ep, roi, color="#bbb", lw=0.6)
    ax[0].plot(ep[k - 1:], np.convolve(roi, np.ones(k) / k, "valid"), color=COLORS["rl"], label=f"train ({k}-ep avg)")
    if te:
        ax[0].plot([int(r["episode"]) for r in te], [float(r["roi_cov"]) for r in te], "o", ms=3,
                   color="#d33", label="greedy test")
    ax[0].set_title("ROI coverage at end of episode (300 steps)"); ax[0].set_xlabel("episode"); ax[0].legend()
    ax[1].plot(ep, [float(r["return"]) for r in tr], color=COLORS["rl"], lw=0.8)
    ax[1].set_title("Episode return"); ax[1].set_xlabel("episode")
    for a in ax: a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(res, "training_curve.png"), dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    fig6(a.results); fig7a(a.results); table1(a.results); training_curve(a.log, a.results)
    print("figures written to", a.results)
