"""
Compare any number of evaluated policies (the .npz files written by evaluate.py) and training runs.

    python tools/compare.py --out results_pheno4d/compare \
        --eval "LSTM (paper)=results_pheno4d/lstm.npz" "GRU=results_pheno4d/gru.npz" ... \
        --ref "LSTM (paper)" \
        --logs "LSTM=runs/pheno4d/log.csv" "GRU=runs/p4d_gru/log.csv" ...

Writes
  <out>_table.md        mean +- std, median, 95% CI of final ROI / occupied coverage, and the
                        difference to --ref with a paired Wilcoxon test (+ win count)
  <out>_coverage.png    coverage vs. step, mean with 95% confidence band
  <out>_training.png    greedy test-episode ROI coverage during training vs. camera steps
                        (x = experience used, so multi-camera runs are compared fairly)

Statistics. evaluate.py seeds the scene generator (--seed 12345), so every policy that starts from
a random pose (RL, greedy) faces the SAME 30 scenes -> paired test (Wilcoxon signed-rank).
random / perimeter start in the corner, which changes the random-number sequence, so their scenes
differ: they are compared unpaired (Mann-Whitney U).
"""
import argparse
import csv
import os

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UNPAIRED = ("random", "perimeter")


def parse(pairs):
    out = []
    for p in pairs:
        label, path = p.split("=", 1)
        out.append((label.strip(), path.strip()))
    return out


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", default=[], help='"label=path.npz" ...')
    ap.add_argument("--logs", nargs="*", default=[], help='"label=log.csv" ...')
    ap.add_argument("--ref", default=None, help="label to compare against (default: first --eval)")
    ap.add_argument("--out", default="results_pheno4d/compare")
    ap.add_argument("--title", default="")
    ap.add_argument("--unpaired", nargs="*", default=[],
                    help="labels evaluated on DIFFERENT scenes (e.g. --split train): use Mann-Whitney")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    runs = []
    for label, path in parse(args.eval):
        if not os.path.exists(path):
            print(f"skip {label}: {path} not found"); continue
        d = np.load(path)
        runs.append(dict(label=label, roi=d["roi"], occ=d["occ"], policy=str(d["policy"])))

    # ---------------------------------------------------------------- table
    if runs:
        ref = next((r for r in runs if r["label"] == (args.ref or runs[0]["label"])), runs[0])
        lines = [f"# {args.title or 'Comparison'}  (final step, {ref['roi'].shape[0]} test episodes each)", "",
                 f"Reference for the tests: **{ref['label']}**", "",
                 "| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for r in runs:
            a, o = r["roi"][:, -1], r["occ"][:, -1]
            row = (f"| {r['label']} | {a.mean():.3f} ± {a.std():.3f} | {np.median(a):.3f} | "
                   f"[{a.mean() - ci95(a):.3f}, {a.mean() + ci95(a):.3f}] | {o.mean():.3f} ± {o.std():.3f} | ")
            if r is ref:
                row += "— | — | — | — |"
            else:
                b = ref["roi"][:, -1]
                paired = (r["policy"] not in UNPAIRED and ref["policy"] not in UNPAIRED and len(a) == len(b)
                          and r["label"] not in args.unpaired and ref["label"] not in args.unpaired)
                if paired:
                    diff = a - b
                    p = stats.wilcoxon(a, b).pvalue if np.any(diff != 0) else 1.0
                    row += f"{diff.mean():+.3f} | {int((diff > 0).sum())}/{len(diff)} | {p:.3g} | paired Wilcoxon |"
                else:
                    p = stats.mannwhitneyu(a, b).pvalue
                    row += f"{a.mean() - b.mean():+.3f} | — | {p:.3g} | Mann-Whitney |"
            lines.append(row)
        lines += ["", "p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the "
                  "reference (paired runs face identical scenes)."]
        open(args.out + "_table.md", "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))

        # ------------------------------------------------------------ coverage curves
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for r in runs:
            for ax, key in zip(axes, ("roi", "occ")):
                c = r[key]; x = np.arange(1, c.shape[1] + 1)
                m, h = c.mean(0), 1.96 * c.std(0, ddof=1) / np.sqrt(len(c))
                ax.plot(x, m, label=f"{r['label']} ({m[-1]:.2f})", lw=1.6)
                ax.fill_between(x, m - h, m + h, alpha=0.15)
        for ax, t in zip(axes, ("ROI (leaf) coverage", "Occupied (stem) coverage")):
            ax.set_xlabel("step"); ax.set_ylabel("coverage of observable cells"); ax.set_title(t)
            ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8, loc="lower right")
        fig.suptitle(args.title)
        fig.tight_layout(); fig.savefig(args.out + "_coverage.png", dpi=150); plt.close(fig)
        print(f"-> {args.out}_table.md, {args.out}_coverage.png")

    # ---------------------------------------------------------------- training curves
    logs = [(l, p) for l, p in parse(args.logs) if os.path.exists(p)]
    if logs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for label, path in logs:
            rows = list(csv.DictReader(open(path)))
            for ax, phase in zip(axes, ("test", "train")):
                rr = [r for r in rows if r["phase"] == phase]
                if not rr:
                    continue
                y = np.array([float(r["roi_cov"]) for r in rr])
                if rr[0].get("env_steps"):                      # new logs: real camera-step count
                    x = np.array([float(r["env_steps"] or "nan") for r in rr]) / 1000
                else:                                           # old logs: episodes x steps/episode
                    x = np.array([int(r["episode"]) for r in rr]) * 300 / 1000
                k = 5 if phase == "test" else 25
                if len(y) >= k:
                    ys = np.convolve(y, np.ones(k) / k, "valid"); xs = x[k - 1:]
                else:
                    ys, xs = y, x
                ax.plot(xs, ys, label=label, lw=1.4)
        axes[0].set_title("greedy test episode (1 camera), moving avg of 5")
        axes[1].set_title("training episodes, moving avg of 25")
        for ax in axes:
            ax.set_xlabel("camera steps of experience (thousands)"); ax.set_ylabel("ROI coverage")
            ax.set_ylim(0, 1); ax.grid(alpha=0.3)
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(args.out + "_training.png", dpi=150); plt.close(fig)
        print(f"-> {args.out}_training.png")


if __name__ == "__main__":
    main()
