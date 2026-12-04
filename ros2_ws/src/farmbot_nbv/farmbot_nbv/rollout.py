"""Pure-numpy helpers for the rollout player (no ROS imports, so they can be tested anywhere)."""
import numpy as np

JOINT_NAMES = ["x_axis", "y_axis", "z_axis", "pan_joint", "tilt_joint"]


class Rollout:
    """One recorded episode (file written by nbv_rl/tools/export_rollout.py)."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.joints = d["joints"].astype(float)                   # (T+1, 5): x, y, z, pan, tilt
        self.pos, self.fwd = d["pos"], d["fwd"]
        self.roi_cov, self.occ_cov = d["roi_cov"], d["occ_cov"]
        self.new_xyz, self.new_lab, self.new_step = d["new_xyz"], d["new_lab"], d["new_step"]
        self.gt_roi, self.gt_occ = d["gt_roi"], d["gt_occ"]
        self.voxel = float(d["voxel_m"])
        self.hfov, self.vfov = float(d["hfov"]), float(d["vfov"])
        self.policy = str(d["policy"])
        self.n_steps = len(self.joints) - 1
        self.pan_cont = np.unwrap(self.joints[:, 3])              # continuous pan: no 359 -> 1 deg jumps

    def joints_at(self, t):
        """Joint values at (fractional) step t: linear interpolation between recorded steps."""
        t = float(np.clip(t, 0, self.n_steps))
        i = min(int(t), self.n_steps - 1) if self.n_steps > 0 else 0
        f = t - i
        j = (1 - f) * self.joints[i] + f * self.joints[min(i + 1, self.n_steps)]
        pan = (1 - f) * self.pan_cont[i] + f * self.pan_cont[min(i + 1, self.n_steps)]
        j[3] = (pan + np.pi) % (2 * np.pi) - np.pi                # report pan in (-pi, pi]
        return j

    def discovered(self, step):
        """Voxels known after `step` steps: (leaf_xyz, stem_xyz)."""
        m = self.new_step <= step
        return self.new_xyz[m & (self.new_lab == 3)], self.new_xyz[m & (self.new_lab == 2)]


def frustum_lines(hfov_deg, vfov_deg, depth):
    """Line segments of the camera's view pyramid in camera_link (x forward, y left, z up)."""
    h, v = np.tan(np.radians(hfov_deg / 2)), np.tan(np.radians(vfov_deg / 2))
    corners = [np.array([depth, s * h * depth, u * v * depth]) for s, u in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    segs = []
    for c in corners:                                            # apex -> corners
        segs += [np.zeros(3), c]
    for a, b in zip(corners, corners[1:] + corners[:1]):         # far rectangle
        segs += [a, b]
    return np.array(segs)
