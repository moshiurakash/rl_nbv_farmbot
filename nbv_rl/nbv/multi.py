"""
Multi-camera training (our extension, not in the paper).

K cameras explore the SAME scene at the same time. They share
  * one map of what is known (a voxel seen by any camera is known for all),
  * one Q-network (parameter sharing: every camera runs the same policy),
  * one replay buffer.
Each camera keeps its own LSTM memory and gets reward only for what IT reveals.

Why: K cameras collect K times more experience per episode and see more diverse situations
(maps partly explored by someone else). The question we test: does such a policy, trained in a
team, still work when it is deployed ALONE (evaluate.py always uses one camera)?

The wrapper re-uses the single-camera environment: it stores each camera's pose and swaps it in
before that camera moves. Cameras move in turn: 0, 1, ..., K-1, 0, 1, ...
"""
import numpy as np

from .raycast import sense


class MultiCameraEnv:
    def __init__(self, env, k):
        self.env, self.k = env, k
        self.max_rounds = env.cfg["max_steps"]         # every camera makes max_steps moves

    def _save(self):
        e = self.env
        return dict(pos=e.pos.copy(), rot=e.rot, rel_move=e.rel_move.copy())

    def _load(self, i):
        c = self.cams[i]
        self.env.pos, self.env.rot, self.env.rel_move = c["pos"].copy(), c["rot"], c["rel_move"].copy()

    def reset(self):
        e = self.env
        e.max_steps = 10 ** 9                          # the wrapper decides when the episode ends
        e.reset()                                      # scene + camera 0
        self.cams = [self._save()]
        for _ in range(1, self.k):                     # extra cameras at their own random poses
            e._place_camera()
            e.rel_move = np.zeros(6, np.float32)
            roi, occ, _ = sense(e.known, e.world, e.pos, e.rot, e.cfg)
            e.found_roi += roi; e.found_occ += occ
            self.cams.append(self._save())
        self.round = 0

    def obs(self, i):
        """Fresh observation for camera i (the shared map may have changed since its last move)."""
        self._load(i)
        return self.env._obs()

    def step(self, i, action):
        self._load(i)
        _, r, _, info = self.env.step(action)
        self.cams[i] = self._save()
        if i == self.k - 1:
            self.round += 1
        done = self.round >= self.max_rounds
        return r, done, info
