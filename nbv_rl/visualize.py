"""
Visualize one evaluation episode in 3D, like the paper's Fig. 5a / Fig. 7a.

evaluate.py saves the first episode of every run as  <out>_trajectory.npy.  This script draws it:
  green = leaf/stem voxels, red = fruit (ROI) voxels, camera path coloured from start (light) to end (dark),
  short blue lines = where the camera was looking, orange pyramid = the camera's final field of view.

    python visualize.py --traj results/check_650_trajectory.npy                 # picture (PNG)
    python visualize.py --traj results/check_650_trajectory.npy --gif           # + animation (GIF)
    python visualize.py --traj results/check_650_trajectory.npy --show          # interactive 3D window (drag to rotate)
"""
import argparse
import os
import numpy as np
from scipy.spatial.transform import Rotation

from nbv.raycast import fov_corners

HFOV, VFOV = 80.0, 60.0      # camera field of view (degrees), as in config.yaml
FRUSTUM_LEN = 70             # drawn length of the view pyramid (voxels); the real range is 300, shortened for readability
WORLD = (400, 400, 150)


def camera_rotation(traj, i):
    """Full camera orientation at step i. Older trajectory files only stored the viewing direction;
    then we rebuild the orientation assuming the camera has no roll (a close approximation)."""
    if "quats" in traj:
        return Rotation.from_quat(traj["quats"][i])
    f = traj["dirs"][i] / np.linalg.norm(traj["dirs"][i])
    left = np.cross([0.0, 0.0, 1.0], f)
    if np.linalg.norm(left) < 1e-6:                      # looking straight up/down
        left = np.array([0.0, 1.0, 0.0])
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    return Rotation.from_matrix(np.column_stack([f, left, up]))


def frustum_lines(pos, rot):
    """The 8 line segments of the camera's view pyramid."""
    lu, ld, ru = fov_corners(pos, rot, HFOV, VFOV, FRUSTUM_LEN)
    rd = ru + (ld - lu)
    corners = [lu, ru, rd, ld]
    segs = [(pos, c) for c in corners]
    segs += [(corners[k], corners[(k + 1) % 4]) for k in range(4)]
    return segs


def draw_scene(ax, traj, upto, title=None, show_dirs=True):
    pos = traj["pos"][:upto + 1]
    ax.scatter(*traj["world_occ"].T, s=0.4, c="#3a8f3a", alpha=0.25, depthshade=False)
    ax.scatter(*traj["world_roi"].T, s=3, c="#d62728", alpha=0.9, depthshade=False)
    t = np.linspace(0, 1, len(pos))
    ax.plot(*pos.T, color="0.35", lw=0.9, alpha=0.7)
    ax.scatter(*pos.T, c=t, cmap="YlOrRd", vmin=-0.15, vmax=1, s=10, depthshade=False)
    if show_dirs:
        for i in range(0, len(pos), 3):
            d = traj["dirs"][i]
            ax.plot(*np.stack([pos[i], pos[i] + 14 * d]).T, color="#1f77b4", lw=0.6, alpha=0.8)
    ax.scatter(*pos[0], marker="*", s=90, c="#2ca02c", edgecolors="k", linewidths=0.5, depthshade=False)
    for a, b in frustum_lines(pos[-1], camera_rotation(traj, upto)):
        ax.plot(*np.stack([a, b]).T, color="#ff9f1c", lw=1.4)
    ax.set_xlim(0, WORLD[0]); ax.set_ylim(0, WORLD[1]); ax.set_zlim(0, WORLD[2])
    ax.set_box_aspect(WORLD)
    ax.set_xlabel("x (cm)", fontsize=8); ax.set_ylabel("y (cm)", fontsize=8); ax.set_zlabel("z (cm)", fontsize=8)
    ax.tick_params(labelsize=7)
    if title:
        ax.set_title(title, fontsize=10)


def coverage_text(traj_path):
    npz = traj_path.replace("_trajectory.npy", ".npz")
    if os.path.exists(npz):
        d = np.load(npz)
        return f"episode 1: fruit coverage {d['roi'][0, -1]:.2f}, leaf coverage {d['occ'][0, -1]:.2f}"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, help="a *_trajectory.npy file written by evaluate.py")
    ap.add_argument("--out", default=None, help="output PNG (default: next to the trajectory file)")
    ap.add_argument("--gif", action="store_true", help="also save an animation")
    ap.add_argument("--show", action="store_true", help="open an interactive window you can rotate")
    args = ap.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    traj = np.load(args.traj, allow_pickle=True).item()
    n = len(traj["pos"]) - 1
    base = args.out or args.traj.replace("_trajectory.npy", "_view.png")
    note = coverage_text(args.traj)

    # --- still picture: perspective view + top view -------------------------------------------
    fig = plt.figure(figsize=(12, 5.2))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    draw_scene(ax1, traj, n, "Perspective view")
    ax1.view_init(elev=28, azim=-60)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    draw_scene(ax2, traj, n, "Top view", show_dirs=False)
    ax2.view_init(elev=89, azim=-90)
    ax2.set_zticks([]); ax2.set_zlabel("")                  # z is meaningless when looking straight down
    legend = [Line2D([], [], ls="", marker="o", color="#3a8f3a", label="leaf / stem"),
              Line2D([], [], ls="", marker="o", color="#d62728", label="fruit (ROI)"),
              Line2D([], [], ls="", marker="o", color="#e8590c", label="camera path (light → dark = start → end)"),
              Line2D([], [], color="#1f77b4", label="viewing direction"),
              Line2D([], [], color="#ff9f1c", label="final field of view"),
              Line2D([], [], ls="", marker="*", color="#2ca02c", markersize=10, label="start")]
    fig.legend(handles=legend, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle(f"Learned camera trajectory ({n} steps)" + (f"  |  {note}" if note else ""), fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(base, dpi=160)
    print("saved", base)

    # --- animation --------------------------------------------------------------------------
    if args.gif:
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig2 = plt.figure(figsize=(6.5, 5))
        ax = fig2.add_subplot(projection="3d")
        frames = list(range(0, n + 1, 4)) + [n]

        def update(k):
            ax.cla()
            draw_scene(ax, traj, k, f"step {k} / {n}", show_dirs=False)
            ax.view_init(elev=28, azim=-60 + 0.25 * k)        # slow camera orbit for a 3D feel
        anim = FuncAnimation(fig2, update, frames=frames)
        gif = base.replace(".png", ".gif")
        anim.save(gif, writer=PillowWriter(fps=12))
        print("saved", gif)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
