"""
Prioritized *episodic* replay buffer (what pfrl's PrioritizedEpisodicReplayBuffer does).

Why episodic? The network has an LSTM, so a training sample must be a short *sequence* of
consecutive steps (length |N| = 5), not a single transition. We therefore store whole
episodes and cut random sub-sequences out of them.

Why prioritized? Episodes with large TD error (where the Q-network is most wrong) are
replayed more often:  P(episode i) ~ p_i,   p_i = (|TD error| + eps) ^ alpha.
New episodes get the current max priority so each is replayed at least once soon.
(The authors run with return_sample_weights=False, i.e. no importance-sampling correction.)

We also store the LSTM state (h, c) at every step. A sampled sequence starts from the state
the agent really had at that moment ("stored state" strategy, like R2D2 without burn-in).
"""
import numpy as np


class EpisodeRecorder:
    """Collects one episode while acting; converted to arrays when the episode ends."""

    def __init__(self):
        self.obs, self.move, self.h, self.c = [], [], [], []
        self.actions, self.rewards, self.dones = [], [], []

    def add_state(self, obs, move, h, c):
        self.obs.append(obs); self.move.append(move); self.h.append(h); self.c.append(c)

    def add_transition(self, action, reward, done):
        self.actions.append(action); self.rewards.append(reward); self.dones.append(done)

    def to_arrays(self):
        return dict(obs=np.stack(self.obs), move=np.stack(self.move).astype(np.float32),
                    h=np.stack(self.h).astype(np.float32), c=np.stack(self.c).astype(np.float32),
                    actions=np.array(self.actions, dtype=np.int64),
                    rewards=np.array(self.rewards, dtype=np.float32),
                    dones=np.array(self.dones, dtype=np.float32))


class PrioritizedEpisodicReplay:
    def __init__(self, capacity, alpha=0.6, eps=1e-8, rng=None):
        self.capacity, self.alpha, self.eps = capacity, alpha, eps
        self.episodes, self.priorities = [], []
        self.n_transitions = 0
        self.rng = rng or np.random.default_rng()

    def __len__(self):
        return len(self.episodes)

    def add_episode(self, ep):
        self.episodes.append(ep)
        self.priorities.append(max(self.priorities, default=1.0))
        self.n_transitions += len(ep["actions"])
        while self.n_transitions > self.capacity:          # FIFO: drop the oldest episodes
            old = self.episodes.pop(0); self.priorities.pop(0)
            self.n_transitions -= len(old["actions"])

    def sample(self, batch_size, seq_len):
        p = np.array(self.priorities, dtype=np.float64)
        p /= p.sum()
        n = min(batch_size, len(self.episodes))
        ep_ids = self.rng.choice(len(self.episodes), size=n, replace=False, p=p)
        batch = {k: [] for k in ["obs", "move", "next_obs", "next_move", "h0", "c0", "nh0", "nc0",
                                 "actions", "rewards", "dones"]}
        for i in ep_ids:
            ep = self.episodes[i]
            T = len(ep["actions"])
            L = min(seq_len, T)
            k = int(self.rng.integers(0, T - L + 1))        # random start of the sub-sequence
            batch["obs"].append(ep["obs"][k:k + L]);         batch["move"].append(ep["move"][k:k + L])
            batch["next_obs"].append(ep["obs"][k + 1:k + L + 1]); batch["next_move"].append(ep["move"][k + 1:k + L + 1])
            batch["h0"].append(ep["h"][k]);  batch["c0"].append(ep["c"][k])       # LSTM state before s_k
            batch["nh0"].append(ep["h"][k + 1]); batch["nc0"].append(ep["c"][k + 1])  # ... before s_{k+1}
            batch["actions"].append(ep["actions"][k:k + L])
            batch["rewards"].append(ep["rewards"][k:k + L])
            batch["dones"].append(ep["dones"][k:k + L])
        return ep_ids, {k: np.stack(v) for k, v in batch.items()}

    def update_priorities(self, ep_ids, td_errors):
        for i, e in zip(ep_ids, td_errors):
            self.priorities[i] = (float(e) + self.eps) ** self.alpha
