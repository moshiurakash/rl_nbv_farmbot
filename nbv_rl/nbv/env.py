"""
P3D environment (paper Sec. V-A-1): a free-floating RGB-D camera in a 400 x 400 x 150 voxel
greenhouse with four plants. One `step()` = one camera action.

    obs  = (m_t, delta_s_t)
           m_t        : observation map, uint8 (20, 36, 18)
           delta_s_t  : relative pose change [dx, dy, dz, d_roll, d_pitch, d_yaw]  (6,)
    reward = 200 * new ROI voxels + 1 * new occupied voxels + 100 * new visited coverage cells
             (- undo_penalty if the action reverses the previous one - no_gain_penalty if no new plant voxel;
              both 0 unless set in the config's reward section)
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .world import load_plants, load_pheno4d, build_world, inside_any_box, ROI, OCC, UNKNOWN
from .raycast import sense, observation_map, make_obs_directions

# 10 discrete actions (paper Sec. IV-C-3). Roll is left out: it barely changes what the camera sees.
ACTIONS = ["forward", "backward", "left", "right", "up", "down",
           "pitch+", "pitch-", "yaw+", "yaw-"]
N_ACTIONS = len(ACTIONS)


class P3DEnv:
    def __init__(self, cfg, seed=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.pheno4d = cfg.get("plant_source", "pepper") == "pheno4d"
        if self.pheno4d:                                         # real plant scans, chosen by train/test split
            ids = cfg["pheno4d_splits"][cfg.get("pheno4d_split", "train")]
            self.plants, self.observable = load_pheno4d(cfg["pheno4d_dir"], ids, cfg["world_shape"][2],
                                                         cfg.get("pheno4d_min_leaf", 0))
            self.plant_pool = sorted(self.plants)
            print(f"Pheno4D {cfg.get('pheno4d_split', 'train')}: {len(self.plant_pool)} scans "
                  f"from {sorted({n[:3] for n in self.plant_pool})}")
        else:                                                    # the paper's 4 pepper models
            self.plants = load_plants(cfg["plant_types"])
        self.gantry = bool(cfg.get("gantry", False))            # FarmBot-style camera (see next_pose)
        self.local_obs_dirs = make_obs_directions(cfg)
        # optional plant shape prediction (Part B): 5 extra observation channels = unknown voxels that the
        # U-Net predicts to be plant, per ray segment. Off unless the config names a shape_model.
        self.shape_pred = None
        if cfg.get("shape_model"):
            from .shape import ShapePredictor
            self.shape_pred = ShapePredictor(cfg["shape_model"], cfg.get("shape_threshold", 0.5))
            self.shape_every = cfg.get("shape_every", 10)
        self.shape = tuple(cfg["world_shape"])
        self.max_steps = cfg["max_steps"]

    # ------------------------------------------------------------------ reset
    def reset(self, start_pose=None):
        cfg = self.cfg
        if self.pheno4d:                                         # 4 random scans (plant + day) per episode
            names = list(self.rng.choice(self.plant_pool, cfg["num_plants"],
                                         replace=len(self.plant_pool) < cfg["num_plants"]))
        elif cfg.get("random_plant_types", False):
            names = list(self.rng.choice(cfg["plant_types"], cfg["num_plants"]))
        else:
            names = list(cfg["plant_types"])[:cfg["num_plants"]]
        self.plant_names = names
        self.world, self.boxes = build_world(self.shape, [self.plants[n] for n in names], self.rng,
                                             cfg["plant_min_distance"], cfg["plant_margin"])
        self.known = np.zeros(self.shape, dtype=np.int8)        # everything starts UNKNOWN
        self.prev_action = None                                  # for the undo penalty
        self.pred_map = None                                     # predicted-plant map (shape_model only)

        # totals for the metrics: all ROI/OCC voxels, and those visible from *somewhere*
        self.roi_total = int((self.world == ROI).sum())
        self.occ_total = int((self.world == OCC).sum())
        if self.pheno4d:                                         # counted per scan by the converter
            self.obs_roi_total = sum(self.observable[n][1] for n in names) + 1e-8
            self.obs_occ_total = sum(self.observable[n][0] for n in names) + 1e-8
        else:
            self.obs_roi_total = sum((self.plants[n] == 2).sum() * cfg["observable_roi_ratio"][n] for n in names) + 1e-8
            self.obs_occ_total = sum((self.plants[n] == 1).sum() * cfg["observable_occ_ratio"][n] for n in names) + 1e-8

        self._place_camera(start_pose)

        vs = cfg["visit_resolution"]
        self.visit = np.zeros(tuple(s // vs for s in self.shape), dtype=np.uint8)
        self.step_count = 0
        self.found_roi = self.found_occ = 0
        self.rel_move = np.zeros(6, dtype=np.float32)
        self.path = [self.pos.copy()]
        self.dirs = [self.rot.as_matrix()[:, 0].copy()]
        self.quats = [self.rot.as_quat()]                          # full orientation (for visualization)

        roi, occ, _ = sense(self.known, self.world, self.pos, self.rot, cfg)
        self.found_roi, self.found_occ = roi, occ
        return self._obs()

    # ------------------------------------------------------------------ step
    def next_pose(self, action):
        """Where action `action` would take the camera, WITHOUT moving it.
        Returns (pos, rot, move, rot_delta, blocked). Also used by the greedy baseline."""
        cfg = self.cfg
        fwd, left, up = self.rot.as_matrix().T
        move, rot_delta = np.zeros(3), Rotation.identity()
        a = ACTIONS[action]
        ms, rs = cfg["move_step"], np.radians(cfg["rot_step"])
        if self.gantry:
            # FarmBot: the gantry moves in world x/y/z; the camera head pans (yaw about world z)
            # and tilts (pitch). "forward" = viewing direction flattened onto the ground plane.
            flat = np.array([fwd[0], fwd[1], 0.0]); flat /= np.linalg.norm(flat) + 1e-9
            side = np.array([-flat[1], flat[0], 0.0])
            z = np.array([0.0, 0.0, 1.0])
            if a == "forward":    move = flat * ms
            elif a == "backward": move = -flat * ms
            elif a == "left":     move = side * ms
            elif a == "right":    move = -side * ms
            elif a == "up":       move = z * ms
            elif a == "down":     move = -z * ms
            elif a == "pitch+":   rot_delta = Rotation.from_rotvec(rs * side)
            elif a == "pitch-":   rot_delta = Rotation.from_rotvec(-rs * side)
            elif a == "yaw+":     rot_delta = Rotation.from_rotvec(rs * z)
            elif a == "yaw-":     rot_delta = Rotation.from_rotvec(-rs * z)
        else:
            if a == "forward":    move = fwd * ms
            elif a == "backward": move = -fwd * ms
            elif a == "left":     move = left * ms
            elif a == "right":    move = -left * ms
            elif a == "up":       move = up * ms
            elif a == "down":     move = -up * ms
            elif a == "pitch+":   rot_delta = Rotation.from_rotvec(rs * left)
            elif a == "pitch-":   rot_delta = Rotation.from_rotvec(-rs * left)
            elif a == "yaw+":     rot_delta = Rotation.from_rotvec(rs * up)
            elif a == "yaw-":     rot_delta = Rotation.from_rotvec(-rs * up)

        # translate unless we would leave the world or enter a plant's bounding box
        new_pos = self.pos + move
        blocked = bool(np.any(new_pos < 0) or np.any(new_pos > np.array(self.shape) - 1)
                       or inside_any_box(new_pos, self.boxes))
        if self.gantry and self._gantry_blocked(new_pos):           # floor limit / z-bar would hit a plant
            blocked = True
        if blocked:
            move, new_pos = np.zeros(3), self.pos.copy()
        new_rot = rot_delta * self.rot                            # rotation about the camera's own axes
        if self.gantry and not self._tilt_ok(new_rot):            # tilt head has a limited range
            rot_delta, new_rot = Rotation.identity(), self.rot
        return new_pos, new_rot, move, rot_delta, blocked

    def _gantry_blocked(self, p):
        """FarmBot: the camera hangs from the bottom of the vertical z-bar. It cannot go below
        gantry_z_min, and it may only go lower than a plant's top where the bar above it stays clear
        of that plant (outside the plant's footprint + gantry_clearance voxels)."""
        if p[2] < self.cfg["gantry_z_min"]:
            return True
        c = self.cfg.get("gantry_clearance", 0)
        for lo, hi in self.boxes:
            if (lo[0] - c <= p[0] <= hi[0] + c and lo[1] - c <= p[1] <= hi[1] + c
                    and p[2] <= hi[2] + c):
                return True
        return False

    def _tilt_ok(self, rot):
        elev = np.degrees(np.arcsin(np.clip(rot.as_matrix()[2, 0], -1, 1)))   # angle of view above horizon
        lo, hi = self.cfg["gantry_tilt_range"]
        return lo - 1e-6 <= elev <= hi + 1e-6

    def step(self, action):
        cfg = self.cfg
        self.pos, self.rot, move, rot_delta, collided = self.next_pose(action)
        # delta_s_t: what the LSTM sees (world-frame translation + Euler angles of the rotation)
        self.rel_move = np.concatenate([move, rot_delta.as_euler("xyz")]).astype(np.float32)

        n_roi, n_occ, n_free = sense(self.known, self.world, self.pos, self.rot, cfg)
        n_visit = self._update_visit()
        self.found_roi += n_roi
        self.found_occ += n_occ
        self.step_count += 1
        self.path.append(self.pos.copy())
        self.dirs.append(self.rot.as_matrix()[:, 0].copy())
        self.quats.append(self.rot.as_quat())

        w = self.reward_w
        reward = w["roi_weight"] * n_roi + w["occ_weight"] * n_occ + w["visit_weight"] * n_visit
        # optional anti-dithering terms (Part B; 0 = paper reward). Actions come in opposite pairs
        # (forward/backward, left/right, up/down, pitch+/-, yaw+/-) at indices 2k, 2k+1, so a ^ 1 undoes a.
        prev = getattr(self, "prev_action", None)
        undo = prev is not None and action == (prev ^ 1)
        reward -= w.get("undo_penalty", 0) * undo
        reward -= w.get("no_gain_penalty", 0) * (n_roi + n_occ == 0)
        self.prev_action = action
        # (the original also checks "all ROI found", but compares against total + 1e-8, so in practice
        #  episodes always run to max_steps; we keep that behaviour)
        done = self.step_count >= self.max_steps
        info = dict(new_roi=n_roi, new_occ=n_occ, new_free=n_free, visit_gain=n_visit, collided=collided,
                    roi_cov=self.found_roi / self.obs_roi_total, occ_cov=self.found_occ / self.obs_occ_total)
        return self._obs(), float(reward), done, info

    reward_w = dict(roi_weight=200, occ_weight=1, visit_weight=100)   # overwritten from config.yaml

    # ------------------------------------------------------------------ helpers
    def _place_camera(self, start_pose=None):
        """Choose the camera start pose (also used to place extra cameras in multi-camera training)."""
        cfg = self.cfg
        self.rot = Rotation.from_quat([0, 0, 1, 1])             # 90 deg about z: looking along +y
        if self.gantry:                                          # FarmBot: above the plants, looking down
            zlo, zhi = cfg["gantry_z_min"], self.shape[2] - 1
            if start_pose is not None:
                self.pos = np.array(start_pose, dtype=float)
                self.pos[2] = max(self.pos[2], zlo)
            else:
                while True:                                      # a random pose the gantry can reach
                    self.pos = np.array([self.rng.uniform(0, self.shape[0] - 1),
                                         self.rng.uniform(0, self.shape[1] - 1), self.rng.uniform(zlo, zhi)])
                    if not self._gantry_blocked(self.pos):
                        break
            yaw = self.rng.uniform(0, 2 * np.pi) if start_pose is None else np.pi / 2
            tilt = np.radians(np.mean(cfg["gantry_tilt_range"]))   # middle of the tilt range (pointing down)
            self.rot = Rotation.from_euler("ZY", [yaw, -tilt])     # intrinsic: yaw about z, then tilt down (no roll)
        elif start_pose is not None:                               # e.g. baselines start in a corner
            self.pos = np.array(start_pose, dtype=float)
        elif cfg["randomize_camera"]:
            while True:
                p = self.rng.integers(0, np.array(self.shape) - 1, size=3)
                if not inside_any_box(p, self.boxes):
                    break
            self.pos = p.astype(float)
        else:
            self.pos = np.array([1.0, 1.0, (self.shape[2] - 1) / 2])


    def _update_visit(self):
        """Coverage map (paper: N_visit). Mark the 3x3x3 block of 16^3-voxel cells around the camera;
        reward = how many of them were not marked before."""
        c = (self.pos // self.cfg["visit_resolution"]).astype(int)
        sl = tuple(slice(max(0, c[i] - 1), min(self.visit.shape[i], c[i] + 2)) for i in range(3))
        gain = int((1 - self.visit[sl]).sum())
        self.visit[sl] = 1
        return gain

    def _obs(self):
        m = observation_map(self.known, self.pos, self.rot, self.local_obs_dirs, self.cfg)
        if self.shape_pred is not None:
            if self.pred_map is None or self.step_count % self.shape_every == 0:      # U-Net every N steps
                self.pred_map = self.shape_pred.predict_map(self.known, self.boxes)
            else:                                                                  # drop what got seen
                self.pred_map &= self.known == UNKNOWN
            extra = observation_map(self.pred_map.view(np.int8), self.pos, self.rot, self.local_obs_dirs,
                                    self.cfg, classes=(1,))
            m = np.concatenate([m, extra])                                         # (25, 36, 18)
        return m, self.rel_move.copy()
