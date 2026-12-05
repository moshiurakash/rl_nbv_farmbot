"""
How far does the FarmBot have to drive, and how long does a scan take, for each view-planning method?

Coverage per *view* (the paper's metric) ignores that a gantry moves slowly: a policy that jumps across
the bed between views can look good per view and still be slow in practice. This script reads the camera
paths that evaluate.py / four_view.py saved ('pos', voxels) and reports, per method:

  * travel distance  = sum of |dx| + |dy| + |dz|    (the gantry's x, y, z axes are separate motors)
  * scan time        = sum over moves of  max(|dx|/v_xy, |dy|/v_xy, |dz|/v_z)   (axes move at the same time)
                       + capture time per view + servo time for a pan/tilt-only step (position unchanged)
  * coverage reached within a time budget, and the time / distance needed to reach a coverage target

Speeds are PLACEHOLDERS (change them to the measured FarmBot):  --v-xy 0.10 m/s, --v-z 0.05 m/s,
--capture 1.0 s per view (settle + depth frame), --servo 0.25 s per 15 deg servo step.

    python tools/travel.py --runs RL=results_partb/paths/farmbot_lstm.npz \
        Greedy=results_partb/paths/farmbot_greedy.npz 4-view=results_partb/farmbot_fourview.npz \
        --out results_partb/farmbot_travel
"""
import argparse

import numpy as np

VOXEL_M = 0.005


def per_step_cost(pos, v_xy, v_z, capture, servo):
    """pos: (episodes, T+1, 3) voxels -> distance (m) and time (s) of each of the T views."""
    d = np.abs(np.diff(pos, axis=1)) * VOXEL_M                   # (E, T, 3) metres per axis
    dist = d.sum(-1)
    move_t = np.maximum(np.maximum(d[..., 0] / v_xy, d[..., 1] / v_xy), d[..., 2] / v_z)
    rotate_only = dist < 1e-6                                    # position unchanged -> a pan/tilt step
    return dist, move_t + capture + servo * rotate_only


def at_budget(cov, cum, budget):
    """coverage reached when the cumulative cost first exceeds the budget (per episode, then mean)."""
    out = []
    for c, t in zip(cov, cum):
        k = np.searchsorted(t, budget, side="right")             # views completed within the budget
        out.append(c[k - 1] if k > 0 else 0.0)
    return float(np.mean(out))


def to_reach(cov, cum, target):
    """median cost to reach the target coverage over the episodes that reach it, and how many do."""
    hits = [t[np.argmax(c >= target)] for c, t in zip(cov, cum) if (c >= target).any()]
    return (float(np.median(hits)) if hits else float("nan")), len(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Label=file.npz (needs 'roi' and 'pos')")
    ap.add_argument("--out", required=True, help="prefix for .md and .png")
    ap.add_argument("--v-xy", type=float, default=0.10)
    ap.add_argument("--v-z", type=float, default=0.05)
    ap.add_argument("--capture", type=float, default=1.0)
    ap.add_argument("--servo", type=float, default=0.25)
    ap.add_argument("--budgets", type=float, nargs="+", default=[60, 120, 300, 600], help="seconds")
    ap.add_argument("--targets", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    args = ap.parse_args()

    rows, curves = [], {}
    for item in args.runs:
        label, path = item.split("=", 1)
        d = np.load(path, allow_pickle=True)
        roi, pos = d["roi"], d["pos"].astype(np.float64)
        if pos.shape[1] == roi.shape[1]:                         # four_view: no start pose, first view free
            pos = np.concatenate([pos[:, :1], pos], axis=1)
        dist, time = per_step_cost(pos, args.v_xy, args.v_z, args.capture, args.servo)
        cum_d, cum_t = np.cumsum(dist, 1), np.cumsum(time, 1)
        curves[label] = (roi, cum_d, cum_t)
        row = {"label": label, "views": roi.shape[1], "final": roi[:, -1].mean(),
               "dist": cum_d[:, -1].mean(), "time": cum_t[:, -1].mean() / 60,
               "m_per_view": dist.mean()}
        for b in args.budgets:
            row[f"b{b:g}"] = at_budget(roi, cum_t, b)
        for tg in args.targets:
            row[f"t{tg:g}"] = to_reach(roi, cum_t, tg)
        rows.append(row)

    head = ("| Method | views | final leaf cov. | travel (m) | m / view | scan time (min) | "
            + " | ".join(f"cov. @ {b / 60:g} min" for b in args.budgets) + " | "
            + " | ".join(f"time to {tg:.0%} (min)" for tg in args.targets) + " |")
    lines = [f"Travel and scan time (FarmBot model: x/y {args.v_xy} m/s, z {args.v_z} m/s, axes simultaneous, "
             f"{args.capture} s per view, {args.servo} s per servo-only step; speeds are placeholders)", "",
             head, "|" + "---|" * (6 + len(args.budgets) + len(args.targets))]
    for r in rows:
        reach = []
        for tg in args.targets:
            med, n = r[f"t{tg:g}"]
            reach.append("never" if n == 0 else f"{med / 60:.1f} ({n}/30)" if n < 30 else f"{med / 60:.1f}")
        lines.append(f"| {r['label']} | {r['views']} | {r['final']:.3f} | {r['dist']:.1f} | {r['m_per_view']:.3f} | "
                     f"{r['time']:.1f} | " + " | ".join(f"{r[f'b{b:g}']:.3f}" for b in args.budgets) + " | "
                     + " | ".join(reach) + " |")
    md = "\n".join(lines) + "\n"
    open(args.out + ".md", "w").write(md)
    print(md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, (roi, cum_d, cum_t) in curves.items():
        grid_t = np.linspace(0, max(c[:, -1].max() for _, _, c in curves.values()), 300)
        grid_d = np.linspace(0, max(c[:, -1].max() for _, c, _ in curves.values()), 300)
        cov_t = np.mean([np.interp(grid_t, np.r_[0, t], np.r_[0, c], right=c[-1]) for c, t in zip(roi, cum_t)], 0)
        cov_d = np.mean([np.interp(grid_d, np.r_[0, t], np.r_[0, c], right=c[-1]) for c, t in zip(roi, cum_d)], 0)
        mark = dict(marker="o", ms=3) if roi.shape[1] < 50 else {}
        axes[0].plot(grid_t / 60, cov_t, label=label, **({} if mark else {}))
        axes[1].plot(grid_d, cov_d, label=label)
    axes[0].set(xlabel="scan time (min, FarmBot model)", ylabel="leaf coverage", title="Coverage vs. scan time")
    axes[1].set(xlabel="gantry travel |dx|+|dy|+|dz| (m)", ylabel="leaf coverage", title="Coverage vs. travel")
    for a in axes:
        a.grid(alpha=0.3); a.set_ylim(0, 1); a.legend()
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print("->", args.out + ".md / .png")


if __name__ == "__main__":
    main()
