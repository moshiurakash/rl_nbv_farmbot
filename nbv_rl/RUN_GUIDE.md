# How to run the reproduction (step by step, macOS)

This guide reproduces the **P3D experiment** of Zeng, Zaenker & Bennewitz (ICRA 2022):
paper **Fig. 6** (coverage curves vs. random and perimeter baselines), **Fig. 7a** (camera path)
and **Table I** (2/4/6/8 plants). All commands are typed in the macOS **Terminal** app.

---

## 0. What you need

| Item | Requirement |
|---|---|
| Computer | Your Mac (Apple silicon or Intel). No GPU needed. |
| Python | 3.10, 3.11 or 3.12 (check with `python3 --version`) |
| Disk | About 2 GB free (mostly for PyTorch) |
| Memory | About 2 GB free RAM while training |
| Time | Setup 10 min, smoke test 3 min, full training about 4 to 8 hours (overnight), evaluation about 1 hour |

---

## 1. Put the code in place

1. Unzip `nbv_rl.zip` (double-click it in Finder).
2. Move the `nbv_rl` folder into `Documents/NBV Papers/`.
3. Open **Terminal** and go into the folder:

```bash
cd ~/Documents/"NBV Papers"/nbv_rl
ls
```

You should see `train.py`, `evaluate.py`, `plot.py`, `config.yaml`, `run_all.sh`, and the folders `nbv/`, `data/` and `tools/`.

> Run every command below **from inside this `nbv_rl` folder**. If you open a new Terminal window, `cd` into it again.

---

## 2. Set up Python (once)

```bash
python3 --version                    # should print 3.10, 3.11 or 3.12
python3 -m venv .venv                # create a private Python environment in this folder
source .venv/bin/activate            # turn it on; your prompt now starts with (.venv)
pip install --upgrade pip
pip install -r requirements.txt      # numpy, scipy, torch, pyyaml, matplotlib (a few minutes)
```

Check that everything imports:

```bash
python -c "import torch, numpy, scipy, yaml, matplotlib; print('OK, torch', torch.__version__)"
```

> **Every new Terminal window:** run `cd ~/Documents/"NBV Papers"/nbv_rl` and then `source .venv/bin/activate` before running anything.

---

## 3. Smoke test (about 3 minutes)

This runs a tiny training job to prove everything works before the long run.

```bash
python train.py --out runs/smoke --episodes 3 --max-steps 30 --start-episodes 1
```

You should see something like:

```
device=cpu  episodes=3  steps/episode=30
ep     1 | return     29023 | ROI cov 0.037 | occ cov 0.027 | eps 0.50 | loss 119.908 | 6s
ep     2 | return     34557 | ROI cov 0.053 | occ cov 0.051 | eps 0.50 | loss 2443.993 | 2s
ep     3 | return     31210 | ROI cov 0.049 | occ cov 0.040 | eps 0.50 | loss 980.412 | 3s
```

The numbers will differ, and the loss jumps around a lot in this tiny test. What matters is that it runs without errors and that `runs/smoke/` now contains
`log.csv` and `model_3.pt`.

Quick check of the evaluation and plotting scripts:

```bash
python evaluate.py --policy random --episodes 2 --max-steps 40 --out results_smoke/random_4plants
python plot.py --results results_smoke
```

**Optional sanity check that the simulator matches the paper:** the random policy should cover
about 20 to 25% of fruit cells after 300 to 400 steps (paper: 22%).

```bash
python evaluate.py --policy random --episodes 3 --out results_smoke/random_check
```

Look at the last line: `final ROI coverage 0.2x`.

---

## 4. Full training (overnight)

```bash
caffeinate -i python train.py --out runs/main
```

- `caffeinate -i` stops the Mac from sleeping while training runs. Keep the lid open and the charger plugged in.
- It trains for **1000 episodes × 300 steps**, the values set in `config.yaml`.

### Reading the output

```
ep   120 | return   2345678 | ROI cov 0.412 | occ cov 0.633 | eps 0.41 | loss 523.7 | 28s
   test   | return   3012345 | ROI cov 0.538 | occ cov 0.701
```

| Column | Meaning |
|---|---|
| `ep` | Episode number |
| `return` | Total reward in that episode (large numbers are normal: 200 points per fruit voxel) |
| `ROI cov` | Fraction of observable **fruit** cells found by the end of the episode |
| `occ cov` | Fraction of observable **leaf** cells found |
| `eps` | Exploration rate: starts at 0.50 and goes down to 0.10 |
| `loss` | Training loss. **`nan` for the first 32 episodes is normal**: learning starts once 32 episodes are stored. |
| `test` line | Every 10 episodes, one episode with no random moves, to measure progress |

**What progress looks like:** `ROI cov` on the `test` lines should rise over a few hundred episodes,
from about 0.2 (random) toward 0.6 to 0.75. RL is noisy, so judge the trend, not single episodes.

### Files it writes

| File | Contents |
|---|---|
| `runs/main/log.csv` | One row per episode (open it in Excel or Numbers) |
| `runs/main/model_50.pt`, `model_100.pt`, … | Checkpoints every 50 episodes |

### Watch progress at any time (in a second Terminal window)

```bash
cd ~/Documents/"NBV Papers"/nbv_rl && source .venv/bin/activate
python plot.py --results results --log runs/main/log.csv
open results/training_curve.png
```

### If training stops (crash, closed laptop, Ctrl-C)

Resume from the latest checkpoint:

```bash
ls runs/main/                      # find the highest model_N.pt, e.g. model_450.pt
caffeinate -i python train.py --out runs/main --resume runs/main/model_450.pt
```

The replay buffer starts empty after a resume, so `loss` shows `nan` again for 32 episodes. That's expected.

---

## 5. Evaluate (about 1 hour)

The paper evaluates **30 episodes × 400 steps**, with ε = 0.15 for the RL policy. The authors used their
**episode-700** checkpoint, so do the same:

```bash
# Fig. 6: RL vs. baselines, 4 plants
python evaluate.py --policy rl --model runs/main/model_700.pt --out results/rl_4plants
python evaluate.py --policy random    --out results/random_4plants
python evaluate.py --policy perimeter --out results/perimeter_4plants

# Table I: generalization to other plant counts
python evaluate.py --policy rl --model runs/main/model_700.pt --num-plants 2 --out results/rl_2plants
python evaluate.py --policy rl --model runs/main/model_700.pt --num-plants 6 --out results/rl_6plants
python evaluate.py --policy rl --model runs/main/model_700.pt --num-plants 8 --out results/rl_8plants
```

Each run prints one line per episode and a summary like
`rl: final ROI coverage 0.712 +- 0.081, occupied 0.843 +- 0.040`.

> Tip: also try your final checkpoint (`model_1000.pt`). If it's better than 700, report both.

---

## 6. Make the figures

```bash
python plot.py --results results --log runs/main/log.csv
open results
```

| Output | Matches paper |
|---|---|
| `results/fig6_coverage.png` | Fig. 6: coverage vs. step, RL / perimeter / random (the legend shows your numbers next to the paper's) |
| `results/fig7a_trajectory.png` | Fig. 7a: camera path of the learned policy around the plants |
| `results/table1.txt` | Table I: ROI coverage for 2, 4, 6 and 8 plants, next to the paper's values |
| `results/training_curve.png` | Learning progress (not in the paper, useful for your report) |

### Paper numbers to compare against (step 400)

| Policy | ROI coverage | Occupied coverage |
|---|---|---|
| Random | ≈ 0.22 | ≈ 0.35 |
| Perimeter | ≈ 0.40 | ≈ 0.55 |
| RL (paper) | ≈ 0.73 | ≈ 0.85 |

| Plants | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| Paper Table I | 0.745 | 0.726 | 0.722 | 0.675 |

Getting within about 5 to 10 points of the paper counts as a successful reproduction. Some differences are
expected; see "Where the paper and the code disagree" in `README.md`.

---

## 7. The one-command version

Steps 2 to 6 are also bundled in one script:

```bash
bash run_all.sh
```

It creates `.venv` if needed, trains, evaluates and plots. Use it when you're confident everything works.
If it stops halfway, run the remaining steps by hand from section 5.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `python3: command not found` | Install Python 3.12 from python.org, or use Anaconda's: `conda create -n nbv python=3.12 -y && conda activate nbv`, then `pip install -r requirements.txt` |
| `pip install torch` fails | Your Python is probably too new or too old. Use 3.10 to 3.12 (see the conda line above). |
| `ModuleNotFoundError: No module named 'nbv'` | You're not in the `nbv_rl` folder. `cd` into it. |
| `ModuleNotFoundError: torch` (or numpy…) | The environment isn't active: `source .venv/bin/activate` |
| Training is very slow (> 90 s per episode) | Close other heavy apps. Try `--threads 4`. On Apple silicon you can try `--device mps`; it isn't always faster for this small network. |
| The Mac went to sleep and training stopped | Use `caffeinate -i …`, keep it plugged in, then resume (section 4). |
| `Killed` or the Mac runs out of memory | In `config.yaml`, lower `replay_capacity` from 40000 to 20000 and restart. |
| `FileNotFoundError: runs/main/model_700.pt` | Training didn't reach episode 700 yet. Use the latest checkpoint (`ls runs/main`). |
| `zsh: permission denied: ./run_all.sh` | Run it as `bash run_all.sh` |

---

## 9. Experiments to try afterwards (edit `config.yaml`, train into a new folder)

| Experiment | Change in `config.yaml` | Train with |
|---|---|---|
| No LSTM memory | `agent: seq_len: 1` | `python train.py --out runs/no_lstm` |
| No exploration bonus | `reward: visit_weight: 0` | `python train.py --out runs/no_visit` |
| Paper's step sizes | `env: move_step: 2.0`, `rot_step: 20.0` | `python train.py --out runs/paper_steps` |
| Full-sphere observation map | `env: obs_v_range: [-90, 90]` | `python train.py --out runs/full_sphere` |

Change one thing at a time and **change it back** before the next experiment.
Copy `config.yaml` first (`cp config.yaml config_original.yaml`) so you can restore it.

---

### Memory experiment: LSTM vs. frame stacking vs. no memory

No config editing needed; choose the memory type on the command line:

```bash
caffeinate -i python train.py --out runs/stack --memory stack        # last 5 moves side by side (Atari-style)
caffeinate -i python train.py --out runs/none  --memory none         # current move only, no memory
# runs/main is your existing LSTM run (the paper's design)
```

Evaluate each the same way (`evaluate.py` reads the memory type from the saved model):

```bash
python evaluate.py --policy rl --model runs/stack/model_700.pt --out results/stack_4plants
python evaluate.py --policy rl --model runs/none/model_700.pt  --out results/none_4plants
```

Compare the `final ROI coverage` lines with your LSTM result (0.733 at episode 700), and compare the
training curves (`python plot.py --results results_stack --log runs/stack/log.csv`).

---

## 10. Where things live

| File | What it does |
|---|---|
| `config.yaml` | Every setting (world, camera, reward, agent, training) |
| `nbv/world.py` | Loads the 4 pepper plants and places them randomly |
| `nbv/raycast.py` | Camera simulation and observation map |
| `nbv/env.py` | The environment: `reset()`, `step()`, reward |
| `nbv/network.py` | CNN + LSTM Q-network (paper Fig. 3) |
| `nbv/replay.py` | Prioritized episodic replay buffer |
| `nbv/agent.py` | Double DQN agent |
| `nbv/baselines.py` | Random and perimeter policies |
| `train.py` / `evaluate.py` / `plot.py` | Train, evaluate, make figures |
| `tools/check_raycast.py` | Checks the camera against a port of the authors' C++ (slow, about 10 min) |
| `README.md` | How the method works and how it maps to the paper |

---

## 11. Training on real plants: Pheno4D (maize + tomato)

The room, camera, actions, reward and network stay the same. Only the plants change:
- The 4 pepper models are replaced by random **Pheno4D scans** (plant + day).
- **Leaves = ROI** (reward 200 each); **stem = occupied** (reward 1 each).
- 1 voxel = **5 mm**, so the room is 2 m × 2 m × 0.75 m and one move is 10 cm.
- **Train plants:** M01–M05, T01–T05. **Test plants (never seen in training):** M06, M07, T06, T07.

### Step 1: convert the point clouds (once, about 5–15 min)

Only the **labelled** scans are used, the files ending in `_a.txt` or `_a.pcd`.
Point `--src` to the folder where you downloaded Pheno4D; subfolders are searched too.

```bash
unset PYTHONPATH
python tools/convert_pheno4d.py --src ~/Downloads/Pheno4D --out data/pheno4d
ls data/pheno4d | head          # M01_0313.npz, M01_0314.npz, ...
```

Each line prints the plant size and the number of stem and leaf voxels.
When loading, two kinds of scans are skipped:
- **Seedlings** with fewer than 100 leaf voxels (`pheno4d_min_leaf` in `config_pheno4d.yaml`; set it to 0 to keep them).
- **Plants taller than 75 cm** (none in Pheno4D).

At the start of training the program prints how many scans it is using.

**Maize labels:** the maize files have two label columns. The *collar* column calls young, unrolling leaves "stem".
The converter therefore uses the *tip* column, where every leaf has its own number, and picks the thin vertical
label as the stem. All leaves, young ones included, count as ROI.

### Step 2: train

```bash
caffeinate -i python train.py --config config_pheno4d.yaml --out runs/pheno4d
```

### Step 3: evaluate on the held-out plants

```bash
python evaluate.py --policy rl --config config_pheno4d.yaml --model runs/pheno4d/model_700.pt --out results_pheno4d/rl_4plants
python evaluate.py --policy random    --config config_pheno4d.yaml --out results_pheno4d/random_4plants
python evaluate.py --policy perimeter --config config_pheno4d.yaml --out results_pheno4d/perimeter_4plants
python plot.py --results results_pheno4d --log runs/pheno4d/log.csv
```

Add `--split train` to evaluate on the training plants instead. The gap between train and test is your
generalization result.
In the figures, "fruit (ROI)" means **leaf** here, and the axis "cm" labels are really ×0.5 (5 mm voxels).

---

## 12. Part B experiments (everything in one script)

```bash
cd ~/Documents/"NBV RL"/nbv_rl && source nbv_env/bin/activate
bash run_partb.sh            # runs everything; safe to stop and start again
bash run_partb.sh status     # what is finished, what is missing
```

The script runs these steps in order. If one stops, it continues from the newest checkpoint.
All results go to `results_partb/`.

| # | Experiment | Training run | Question it answers |
|---|---|---|---|
| 1 | Paper agent (LSTM) on Pheno4D vs. greedy / perimeter / random | `runs/pheno4d` | Does learned NBV beat the classic planners on real plants it has never seen? |
| 2 | GRU, Transformer instead of the LSTM | `runs/p4d_gru`, `runs/p4d_transformer` | Which memory works best? |
| 3 | 3 cameras during training, 1 camera at test | `runs/p4d_multi3` | Does team training learn faster, and does the policy still work alone? |
| 4 | FarmBot gantry camera | `runs/farmbot` | How much does a real Cartesian robot's motion limit coverage? |
| 5 | Frame stacking on Pheno4D | `runs/p4d_stack` | Repeats the pepper memory result on real plants |
| 6 | Supervised-pretrained CNN encoder | `runs/p4d_pretrained` | Does supervised transfer learning help RL? |

Each training run is 700 episodes, about 8 h on a MacBook.

**Tables and figures** (written at the end, or any time with the `python tools/compare.py ...` lines at the bottom of the script):
- `*_table.md`: mean ± std, 95% CI, and a significance test against the reference.
  - RL variants and greedy face the *same 30 test scenes*, so they get a paired Wilcoxon test and a win count.
  - Random and perimeter start in a corner, so their scenes differ; they get an unpaired Mann-Whitney test.
- `*_coverage.png`: coverage vs. step, with 95% confidence bands.
- `*_training.png`: learning curves against **camera steps of experience**. This puts the 3-camera run on the same x-axis as the single-camera runs.

### The new options (also usable by hand)

| Option | Meaning |
|---|---|
| `train.py --memory gru` | GRU(96) instead of LSTM(96) |
| `train.py --memory transformer --stack-len 16` | 1 self-attention layer over the last 16 moves |
| `train.py --agents 3` | 3 cameras per training scene: shared map, shared network, separate memories |
| `train.py --pretrained data/pretrain/encoder.pt` | start the CNN from supervised weights; RL fine-tunes them |
| `evaluate.py --policy greedy` | one-step volumetric-information-gain planner (uses only its own map) |
| `--config config_farmbot.yaml` | camera on a gantry above the bed: z ≥ 47.5 cm, looks 20–85° down, pans and tilts, no roll |

### Supervised pretraining (step 6), if you want to redo it yourself
```bash
python tools/make_pretrain_data.py --episodes 40 --worker 0     # ~2 h; run a 2nd copy with --worker 1
python tools/pretrain_encoder.py                                # a few minutes -> data/pretrain/encoder.pt
```
The dataset pairs each observation map with how many new leaf voxels each of the 10 moves would reveal.
It is made from training plants only.
