"""
Q-network of the paper (Fig. 3), layer sizes taken from the authors' `NetworkObsMoveLstm`.

    O-Module (spatial):  observation map m_t (20 x 36 x 18)
                         -> Conv(20->36, k4 s2 p1) -> ReLU -> Conv(36->48, k4 s2 p1) -> ReLU
                         -> flatten (48*9*4 = 1728) -> FC 512 -> FC 256 -> FC 64
    T-Module (temporal): pose changes -> 64 numbers. Three versions, chosen with `memory`:
        "lstm"  (paper)  delta_s (6) -> FC 64 -> FC 128 -> LSTM(96) -> FC 64
        "stack" (frame stacking, like Atari DQN)
                         last N pose changes side by side (6*N) -> FC 64 -> FC 128 -> FC 64
        "none"  (no memory, ablation)
                         current delta_s only (6) -> FC 64 -> FC 128 -> FC 64
        "gru"   like "lstm" but with a GRU(96): same idea, one gate fewer, no separate cell state
        "transformer"
                         last N pose changes as N tokens: each token FC 64 -> FC 128, + position
                         embedding -> 1 self-attention layer (4 heads) -> newest token -> FC 64
    Head:                concat(64 + 64) -> FC 64 -> FC 10  = Q(s, a) for the 10 actions

Shapes: every forward pass takes a *sequence*: obs (B, T, 20, 36, 18), move (B, T, move_dim).
Acting uses B = 1, T = 1. Only "lstm" and "gru" use and update the hidden state (h, c)
(the GRU only uses h); the others return it unchanged, so the agent and replay code are the same
for every version.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


MEMORY_TYPES = ("lstm", "gru", "stack", "transformer", "none")
HISTORY_MEMORIES = ("stack", "transformer")         # these get the last N moves as input


class NBVQNet(nn.Module):
    def __init__(self, n_actions=10, in_channels=20, lstm_hidden=96, memory="lstm", stack_len=5):
        super().__init__()
        assert memory in MEMORY_TYPES, memory
        self.memory, self.stack_len, self.lstm_hidden = memory, stack_len, lstm_hidden
        self.o_module = nn.Sequential(
            nn.Conv2d(in_channels, 36, kernel_size=4, stride=2, padding=1), nn.ReLU(),   # 36x18 -> 18x9
            nn.Conv2d(36, 48, kernel_size=4, stride=2, padding=1), nn.ReLU(),            # 18x9  -> 9x4
            nn.Flatten(),
            nn.Linear(48 * 9 * 4, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
        )
        self.move_dim = 6 * stack_len if memory in HISTORY_MEMORIES else 6
        tok_dim = 6 if memory == "transformer" else self.move_dim      # transformer: one token per move
        self.t_pre = nn.Sequential(nn.Linear(tok_dim, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU())
        if memory == "lstm":
            self.lstm = nn.LSTM(128, lstm_hidden, batch_first=True)
            self.t_post = nn.Sequential(nn.Linear(lstm_hidden, 64), nn.ReLU())
        elif memory == "gru":
            self.gru = nn.GRU(128, lstm_hidden, batch_first=True)
            self.t_post = nn.Sequential(nn.Linear(lstm_hidden, 64), nn.ReLU())
        elif memory == "transformer":
            self.pos_emb = nn.Parameter(torch.zeros(stack_len, 128))  # learned "how many steps ago"
            nn.init.normal_(self.pos_emb, std=0.02)
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.0,
                                               batch_first=True)
            self.attn = nn.TransformerEncoder(layer, num_layers=1)
            self.t_post = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
        else:                                   # plain fully connected layer instead of the LSTM
            self.t_post = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, n_actions)

    def initial_state(self, batch=1, device="cpu"):
        z = torch.zeros(1, batch, self.lstm_hidden, device=device)
        return (z, z.clone())

    def forward(self, obs, move, hidden):
        B, T = obs.shape[:2]
        o = self.o_module(obs.reshape(B * T, *obs.shape[2:]).float()).reshape(B, T, -1)   # per-step CNN
        if self.memory == "transformer":
            N = self.stack_len
            tok = move.float().reshape(B * T, N, 6)               # N past moves, newest first
            x = self.t_pre(tok) + self.pos_emb                    # (B*T, N, 128)
            x = self.attn(x)                                      # every move attends to every other
            t = x[:, 0].reshape(B, T, 128)                        # read out at the newest move
        else:
            t = self.t_pre(move.float())
        if self.memory == "lstm":
            t, hidden = self.lstm(t, hidden)    # memory carried in the hidden state
        elif self.memory == "gru":
            h, c = hidden
            t, h = self.gru(t, h)               # GRU has no cell state; keep c (zeros) for the replay code
            hidden = (h, c)
        t = self.t_post(t)
        q = self.fc2(F.relu(self.fc1(torch.cat([o, t], dim=-1))))
        return q, hidden                        # q: (B, T, n_actions)
