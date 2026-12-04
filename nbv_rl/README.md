# Reproducing "Deep RL for Next-Best-View Planning in Agricultural Applications"

Zeng, Zaenker & Bennewitz, ICRA 2022. This is a compact PyTorch rebuild of the paper's **P3D experiment**
(Fig. 6, Fig. 7a, Table I). Hyperparameters the paper leaves out were taken from the authors' code
([zengxyu/vpp-learning](https://github.com/zengxyu/vpp-learning)), and the plant voxel models come from that repo.
The ROS/Gazebo arm experiment (Fig. 7b–d) is not included yet.

---

## 1. Running it

```bash
cd "NBV Papers/nbv_rl"
bash run_all.sh            # creates .venv, trains, evaluates, plots   (several hours)
```

Or step by step:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

python train.py --out runs/smoke --episodes 3 --max-steps 30 --start-episodes 1   # 1-minute sanity check
python train.py --out runs/main                                                   # real run, 1000 episodes
python evaluate.py --policy rl --model runs/main/model_700.pt --out results/rl_4plants
python evaluate.py --policy random    --out results/random_4plants
python evaluate.py --policy perimeter --out results/perimeter_4plants
python plot.py --results results --log runs/main/log.csv
```

**Timing:** one 300-step episode took ~30 s on a slow 2-core cloud machine, and an Apple-silicon Mac should be
faster. Plan for roughly 4–8 h for 1000 episodes; overnight is safest. `run_all.sh` uses `caffeinate` so the Mac
doesn't sleep. The `loss` column shows `nan` for the first 32 episodes. That's expected: learning only starts once
32 episodes are in the replay buffer, as in the authors' setup.

You can watch progress while it trains: every line printed is one episode, and `runs/main/log.csv` holds the
same data. Run `python plot.py --log runs/main/log.csv` at any time to get `results/training_curve.png`.

**What to expect (paper, 4 plants, 400 steps):** the RL policy covers ~73% of observable ROI cells and ~85% of
observable occupied cells, the perimeter baseline ~40% / 55%, and the random baseline ~22% / 35%.

---

## 2. The idea in one picture

```
        ┌────────── environment (nbv/env.py) ──────────┐
        │ ground-truth voxel world (4 plants + fruit)  │
 action │   camera pose  ──► ray casting (sense) ──►   │ known map (unknown/free/occ/ROI)
 a_t ──►│                                              │        │
        │ reward = 200·new ROI + 1·new occ + 100·new visit cells │
        └───────────────────────────────────────────────┘        ▼
                                                   observation map m_t  (20×36×18)
                                                   pose change Δs_t     (6)
                                                         │
        ┌──────────── Q-network (nbv/network.py) ────────▼─────────────┐
        │  O-module: CNN on m_t ─┐                                     │
        │                        ├─► FC ─► Q(s, a) for the 10 actions  │
        │  T-module: LSTM on Δs ─┘                                     │
        └──────────────────────────────────────────────────────────────┘
              trained with Double DQN + prioritized episodic replay (nbv/agent.py, nbv/replay.py)
```

The robot does not know where the fruits are. It has to learn **where to look next**, using:
- **What it knows so far** about space around it (the observation map), including **where it knows nothing**
  (the "unknown" channels push it to explore), and
- **How it has moved recently** (the LSTM memory), so it doesn't just oscillate back and forth.

---

## 3. File by file, mapped to the paper

| File | Paper section | What it does |
|---|---|---|
| `config.yaml` | all | Every number in one place, commented. |
| `nbv/world.py` | V-A-1 | Loads 4 plant models (1 voxel = 1 cm, ~85 cm tall), randomly rotates/mirrors them, places them in a 400×400×150 world. Labels: 0 unknown, 1 free, 2 occupied (leaf), 3 ROI (fruit). |
| `nbv/raycast.py` → `sense()` | IV-B | The camera simulator. 80×60 rays to a 300-voxel range; walk each ray 1 voxel at a time; stop at the first leaf/fruit (occlusion). Newly seen voxels get their true label copied into the robot's *known map*. The paper uses an OctoMap for this; a dense voxel grid does the same job. |
| `nbv/raycast.py` → `observation_map()` | IV-C-2, Fig. 4 | The network input. From the camera, cast 36×18 rays, cut each 200-voxel ray into 5 depth segments, and count unknown/free/occupied/ROI voxels in each segment → tensor (4·5, 36, 18). It works like a "spherical depth-binned histogram" of the known map, and it compresses a 24-million-voxel world into 13k numbers. |
| `nbv/env.py` | III, IV-C-1/3/4 | `reset()` / `step(action)`. 10 actions: ±forward, ±left, ±up, ±pitch, ±yaw (20 cm / 15°). Moves into a plant's bounding box or outside the world are cancelled. Builds the reward and the coverage ("visit") map. |
| `nbv/network.py` | IV-D, Fig. 3 | O-module (2 conv + 3 FC) and T-module (FC → LSTM(96) → FC), concatenated → 10 Q-values. |
| `nbv/replay.py` | IV-A | Prioritized replay over whole episodes; samples 5-step sub-sequences (needed for the LSTM) and stores the LSTM state at each step. |
| `nbv/agent.py` | IV-A | Double DQN update, ε-greedy exploration, soft target network. |
| `nbv/baselines.py` | V-B-1 | Random and perimeter policies. |
| `train.py`, `evaluate.py`, `plot.py` | V | Training loop, 30-episode evaluation, figures. |
| `tools/check_raycast.py` | — | Checks the fast NumPy camera against a line-by-line port of the authors' C++ loop (same counts; ~6 of 52k voxels differ from float rounding). |
| `tools/convert_plants.py` | — | How the plant `.npz` files were made from the authors' Cap'n Proto `.cvx` voxel grids. |

### Key equations

**Reward** (IV-C-4): `R = α·N_roi + β·N_occ + γ·N_visit` with α = 200, β = 1, γ = 100.
`N_visit` counts how many of the 16³-voxel coverage cells around the camera (3×3×3 neighbourhood) are visited
for the first time. It rewards going somewhere new even when nothing new is seen.

**Double DQN target** (in `agent.update`):
```
a*  = argmax_a Q_online(s', a)            # choose with the online net
y   = r + γ · (1 − done) · Q_target(s', a*)   # evaluate with the slow target net
loss = Huber(Q_online(s, a) − y)
```
Plain DQN uses `max_a Q_target(s', a)`, which over-estimates, because the max of noisy estimates is biased upward.
Double DQN decouples choosing from evaluating.

**Prioritized replay:** `P(episode i) ∝ (|TD error_i| + ε)^0.6`. The net trains more on experience it predicts badly.

**Why an LSTM, and why sequences?** One observation map doesn't tell the agent where it just came from. The
LSTM reads the last 5 pose changes Δs, so training samples must be 5 consecutive steps, and each sequence starts
from the LSTM state stored when the data was collected.

---

## 4. Where the paper and the code disagree (and what we did)

| Item | Paper says | Authors' code | This rebuild |
|---|---|---|---|
| Translation step | 2 cm | 20 voxels = 20 cm | **20 cm** (the code produced the results) |
| Rotation step | 20° | 15° | **15°** |
| Episode end | 300 steps | 300 steps (the "all ROI found" check never fires) | 300 steps |
| Observation map coverage | full sphere | pitch 0→180° about camera-left only covers the **half-sphere below the camera's horizon** | same as code (faithful); try `obs_v_range: [-90, 90]` as an experiment |
| Observation map values | — | raw counts 0–40, no normalisation | same |
| Prioritized replay | per transition | per **episode**, no importance weights | per episode |
| Plant overlap | — | later plant overwrites earlier one | `max()` merge (fruit kept). Minor difference. |
| Implementation | OctoMap + C++ | C++ pybind11 + custom pfrl fork + Panda3D | pure NumPy + PyTorch (vectorised ray casting) |

Unknown in both: the exact number of training episodes behind Fig. 6. The authors' evaluation script loads the
**episode-700** checkpoint, so `config.yaml` trains to 1000 and `run_all.sh` evaluates 700.

---

## 5. Ideas once it works (toward your basil / FarmBot project)

- Swap the plant `.npz` files for voxelised scans of your basil plant; set ROI = leaves you care about.
- A FarmBot is a Cartesian gantry: restrict the action set to x/y/z moves plus camera pan/tilt.
- Ablations worth running: no LSTM (`seq_len: 1`), no visit reward (`visit_weight: 0`), full-sphere observation map.
