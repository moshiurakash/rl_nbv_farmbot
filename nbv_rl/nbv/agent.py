"""
Double DQN agent (paper Sec. IV-A), with a choice of memory: LSTM (paper), frame stacking, or none.

DQN:        learn Q(s, a) with a neural net; target  y = r + gamma * max_a' Q_target(s', a')
Double DQN: pick a' with the *online* net, evaluate it with the *target* net
            y = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))  -> less over-estimation
Target net: a slowly moving copy, theta_target <- (1 - tau) theta_target + tau theta  (every 20 steps)
Loss:       Huber (smooth L1), as in pfrl's default (clip_delta=True)
"""
import copy
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F

from .network import NBVQNet, HISTORY_MEMORIES
from .replay import PrioritizedEpisodicReplay, EpisodeRecorder


class DDQNAgent:
    def __init__(self, cfg, n_actions=10, device="cpu", seed=0):
        self.cfg, self.n_actions, self.device = cfg, n_actions, torch.device(device)
        self.rng = np.random.default_rng(seed)
        # memory = "lstm" (paper), "stack" (last N moves side by side) or "none" (current move only)
        self.memory = cfg.get("memory", "lstm")
        self.stack_len = cfg.get("stack_len", 5)
        self.in_channels = cfg.get("in_channels", 20)          # 25 with the shape-prediction channels
        self.net = NBVQNet(n_actions, in_channels=self.in_channels, memory=self.memory,
                           stack_len=self.stack_len).to(self.device)
        self.target = copy.deepcopy(self.net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], eps=cfg["adam_eps"])
        self.sched = torch.optim.lr_scheduler.MultiStepLR(self.opt, cfg["lr_milestones"], cfg["lr_decay"])
        self.replay = PrioritizedEpisodicReplay(cfg["replay_capacity"], cfg["per_alpha"], cfg["per_eps"], self.rng)
        self.total_steps = 0
        self.last_loss = float("nan")

    # ------------------------------------------------------------ acting
    def epsilon(self):
        c = self.cfg
        frac = min(1.0, self.total_steps / c["eps_decay_steps"])
        return c["eps_start"] + frac * (c["eps_end"] - c["eps_start"])

    def begin_episode(self, record=True):
        self.hidden = self.net.initial_state(1, self.device)
        self.recorder = EpisodeRecorder() if record else None
        # frame stacking: remember the last N pose changes (start with zeros = "no move yet")
        self.move_hist = deque([np.zeros(6, np.float32)] * self.stack_len, maxlen=self.stack_len)

    # multi-camera training: one shared network, but every camera keeps its own memory
    def get_context(self):
        return (self.hidden, self.recorder, self.move_hist)

    def set_context(self, ctx):
        self.hidden, self.recorder, self.move_hist = ctx

    def _move_input(self, mv):
        """What the T-Module receives. For "stack"/"transformer": the newest pose change first, then
        older ones, concatenated into one vector of 6*N numbers. Otherwise: just the current pose change."""
        if self.memory not in HISTORY_MEMORIES:
            return mv
        self.move_hist.appendleft(np.asarray(mv, np.float32))
        return np.concatenate(list(self.move_hist))

    @torch.no_grad()
    def act(self, obs, eps):
        """obs = (map, move). Always runs the net (to update the LSTM memory), then epsilon-greedy."""
        m, mv = obs
        mv = self._move_input(mv)
        h, c = self.hidden
        if self.recorder is not None:
            self.recorder.add_state(m, mv, h[0, 0].cpu().numpy(), c[0, 0].cpu().numpy())
        m_t = torch.as_tensor(m, device=self.device)[None, None]
        mv_t = torch.as_tensor(mv, device=self.device)[None, None]
        q, self.hidden = self.net(m_t, mv_t, self.hidden)
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        return int(q[0, 0].argmax())

    def observe(self, action, reward, done, next_obs):
        """Store the transition; train; at episode end push the episode into the replay buffer."""
        self.recorder.add_transition(action, reward, done)
        self.total_steps += 1
        if done:
            h, c = self.hidden                                   # state *after* the last obs: for s_T
            self.recorder.add_state(next_obs[0], self._move_input(next_obs[1]),
                                    h[0, 0].cpu().numpy(), c[0, 0].cpu().numpy())
            self.replay.add_episode(self.recorder.to_arrays())
        if (len(self.replay) >= self.cfg["replay_start_episodes"]
                and self.total_steps % self.cfg["update_interval"] == 0):
            self.last_loss = self.update()
        if self.total_steps % self.cfg["target_update_interval"] == 0:
            self.soft_update()

    # ------------------------------------------------------------ learning
    def update(self):
        ids, b = self.replay.sample(self.cfg["batch_size"], self.cfg["seq_len"])
        T = lambda k, dt=None: torch.as_tensor(b[k], device=self.device, dtype=dt)
        hidden0 = (T("h0")[None], T("c0")[None])                 # (1, B, 96)
        nhidden0 = (T("nh0")[None], T("nc0")[None])

        q, _ = self.net(T("obs"), T("move"), hidden0)            # (B, L, A)
        q_taken = q.gather(2, T("actions")[..., None]).squeeze(2)

        with torch.no_grad():
            q_next_online, _ = self.net(T("next_obs"), T("next_move"), nhidden0)
            q_next_target, _ = self.target(T("next_obs"), T("next_move"), nhidden0)
            a_star = q_next_online.argmax(2, keepdim=True)        # Double DQN: choose with online ...
            q_next = q_next_target.gather(2, a_star).squeeze(2)    # ... evaluate with target
            y = T("rewards") + self.cfg["gamma"] * (1 - T("dones")) * q_next

        loss = F.smooth_l1_loss(q_taken, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        td = (q_taken - y).abs().mean(1).detach().cpu().numpy()  # one priority per sampled episode
        self.replay.update_priorities(ids, td)
        return loss.item()

    @torch.no_grad()
    def soft_update(self):
        tau = self.cfg["soft_tau"]
        for p_t, p in zip(self.target.parameters(), self.net.parameters()):
            p_t.mul_(1 - tau).add_(tau * p)

    # ------------------------------------------------------------ io
    def save(self, path):
        torch.save({"net": self.net.state_dict(), "target": self.target.state_dict(),
                    "opt": self.opt.state_dict(), "steps": self.total_steps,
                    "arch": {"memory": self.memory, "stack_len": self.stack_len,
                             "in_channels": self.in_channels}}, path)

    def load_pretrained_encoder(self, path):
        """Copy a supervised-pretrained O-module (CNN) into the online and target networks.
        All weights stay trainable: RL fine-tunes them."""
        sd = torch.load(path, map_location=self.device)["o_module"]
        self.net.o_module.load_state_dict(sd)
        self.target.o_module.load_state_dict(sd)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ck["net"]); self.target.load_state_dict(ck["target"])
        self.opt.load_state_dict(ck["opt"]); self.total_steps = ck["steps"]
