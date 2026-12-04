"""
The two baselines of Fig. 6 (ported from the authors' code).

Random policy:    uniformly random action each step.
Perimeter policy: walk along the walls of the room facing inwards; after every move do two
                  random rotations and rotate back; at a corner turn 90 deg (6 x 15 deg yaw).
Both start in a corner, (1, 1, mid-height), looking along +y, as in the authors' evaluation scripts.
"""
import numpy as np

RIGHT, PITCH_P, PITCH_N, YAW_P, YAW_N = 3, 6, 7, 8, 9
UNDO = {PITCH_P: PITCH_N, PITCH_N: PITCH_P, YAW_P: YAW_N, YAW_N: YAW_P}


class RandomPolicy:
    def __init__(self, n_actions=10, seed=0):
        self.n, self.rng = n_actions, np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs):
        return int(self.rng.integers(self.n))


class PerimeterPolicy:
    def __init__(self, world_shape, move_step, seed=0):
        self.rng = np.random.default_rng(seed)
        self.nx = int(world_shape[0] / move_step)
        self.ny = int(world_shape[1] / move_step)

    def reset(self):
        self.plan, self.t = [], 0
        for _ in range(2):                                   # two laps
            for n in (self.nx, self.ny, self.nx, self.ny):   # four walls
                for _ in range(n):
                    self.plan.append(RIGHT)                  # sideways step (camera faces inward)
                    rots = list(self.rng.integers(PITCH_P, YAW_N + 1, 2))
                    self.plan += rots + [UNDO[r] for r in reversed(rots)]
                self.plan += [YAW_P] * 6                     # turn the corner (90 deg)

    def act(self, obs):
        a = self.plan[self.t % len(self.plan)]
        self.t += 1
        return int(a)


class GreedyPolicy:
    """
    Classic one-step next-best-view planner (volumetric information gain), the usual non-learned
    baseline: for each of the 10 actions, look at the pose it leads to and count how many UNKNOWN
    voxels the camera would see there, using only the robot's own map (rays stop at known obstacles
    and pass through unknown space). Take the action with the largest count; random if all are 0.
    It plans one step ahead and has no memory, but it uses the full 3-D map, which the RL agent only
    sees through the compressed 20 x 36 x 18 observation map.
    `ray_scale` < 1 uses fewer rays for this estimate (faster; the real sensing is unchanged).
    """
    def __init__(self, env, seed=0, ray_scale=0.5):
        from .raycast import unknown_in_view
        self.env, self.rng, self._gain = env, np.random.default_rng(seed), unknown_in_view
        self.cam = dict(env.cfg, hrays=max(4, int(env.cfg["hrays"] * ray_scale)),
                        vrays=max(3, int(env.cfg["vrays"] * ray_scale)))

    def reset(self):
        pass

    def act(self, obs):
        gains = np.zeros(10)
        for a in range(10):
            pos, rot, _, _, blocked = self.env.next_pose(a)
            gains[a] = self._gain(self.env.known, pos, rot, self.cam)
        if gains.max() <= 0:
            return int(self.rng.integers(10))
        return int(self.rng.choice(np.flatnonzero(gains == gains.max())))
