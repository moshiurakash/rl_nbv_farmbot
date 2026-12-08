# RL Next-Best-View Planning for 3D Plant Reconstruction — from simulation to a FarmBot

**Md Moshiur Rahman** · CS 5325 Reinforcement Learning, Texas State University, Fall 2026

A PyTorch reproduction and extension of
*Zeng, Zaenker & Bennewitz, "Deep Reinforcement Learning for Next-Best-View Planning in Agricultural
Applications", ICRA 2022*: a Double-DQN agent with an LSTM memory moves an RGB-D camera to discover as
much of the plants (leaves = regions of interest) as possible in a limited number of views.

| Part | What | Where |
|---|---|---|
| A | Reproduction of the paper's P3D experiment (synthetic pepper plants) | `nbv_rl/` (`config.yaml`) |
| B | Real plants (Pheno4D maize + tomato scans), held-out test plants | `config_pheno4d.yaml` |
| B | Baselines: random, perimeter (fixed orbit), greedy information gain, fixed 4-view routine | `nbv/baselines.py`, `tools/four_view.py` |
| B | Memory ablation: LSTM vs GRU vs Transformer vs frame stacking | `train.py --memory ...` |
| B | Multi-camera training (3 cameras share map + policy), tested with 1 camera | `train.py --agents 3`, `nbv/multi.py` |
| B | Supervised pretraining of the CNN encoder, transferred to RL | `tools/make_pretrain_data.py`, `tools/pretrain_encoder.py` |
| B | FarmBot gantry + 2-DOF pan-tilt camera (high-only and low-reach z-axis), plants scaled to the physical test size | `config_farmbot*.yaml`, `tools/scale_pheno4d.py` |
| B | Full-plant reward (stem = leaf, anti-dithering penalties) | `config_farmbot_full.yaml` |
| B | ROS 2 Jazzy demo: the FarmBot model executes a policy episode in RViz | `ros2_ws/src/farmbot_nbv/` |

Results: `results/` (tables with mean ± std, 95 % CI and paired significance tests, coverage and training curves).

## Repository layout
```
nbv_rl/                 RL simulator, agent, training, evaluation, analysis (Python, PyTorch)
  nbv/                  env (voxel world + ray-casting camera), network, agent, replay, baselines, multi-camera
  tools/                data conversion, pretraining, four-view baseline, comparison tables, rollout export
  run_partb.sh          runs every Part B experiment in order (resumable)
  RUN_GUIDE.md          step-by-step guide
ros2_ws/src/
  farmbot_description/  3-axis FarmBot URDF (RViz / Gazebo starter)
  farmbot_nbv/          FarmBot + pan-tilt + depth camera URDF, rollout player node, launch + RViz config
results/                saved evaluations (.npz), logs, tables and figures of every experiment
models/                 final trained agents and networks
media/                  demo video (RViz)
run.sh                  the one command (setup + report tables + smoke test)
```

## Run it: one command
**From the course ZIP** (code, results, the main trained agent and the converted Pheno4D plants are all included):
```bash
cd code
bash run.sh
```
**From GitHub** (the Pheno4D plants are not redistributed here: add them first as in *Getting the real plants*
below, or the script runs on generated demo plants and skips step 4):
```bash
git clone https://github.com/moshiurakash/rl_nbv_farmbot.git && cd rl_nbv_farmbot
bash run.sh
```
`run.sh` does everything in one go (about 1 hour on a laptop CPU, Python 3.10+):
1. **sets up Python**: uses `python3` if it already has the packages, otherwise creates `.venv/` and installs
   `nbv_rl/requirements.txt` (exact versions used; falls back to current versions if they are not available);
2. **rebuilds every table and figure of the report** from the saved evaluations in `results/` -> `results_rebuilt/` (~1 min);
3. **smoke test of the whole pipeline** (~5 min): trains a small agent for 10 episodes, then evaluates it, the trained
   agent (`models/pheno4d_lstm.pt`), greedy and random on 3 short scenes -> `nbv_rl/results_quick/`;
4. **re-runs the main experiment of the report** (~50 min): the trained agent and the greedy, perimeter and random
   baselines on **the same 30 test scenes** (held-out Pheno4D plants, 400 views each, seed 12345), with paired tests,
   and prints the new numbers next to the report's -> `results_reproduced/`. If it is interrupted, run it again:
   finished evaluations are kept.

| Command | What | Time (laptop CPU) |
|---|---|---|
| `bash run.sh` | all four steps above | ~1 h |
| `bash run.sh quick` | steps 1-3 (setup, report tables, smoke test) | ~7 min |
| `bash run.sh eval` | steps 1 and 4 (re-run of the 30-scene main experiment) | ~50 min |
| `bash run.sh tables` | steps 1 and 2 (report tables and figures only) | ~1 min |
| `bash run.sh full` | **every Part B experiment from scratch**, training included (needs Pheno4D) | ~4 days |
| `cd nbv_rl && bash run_fullplant.sh` | the run added after `run_partb.sh` (full-plant reward) | ~8 h |

Manual install instead: `cd nbv_rl && python3 -m venv nbv_env && source nbv_env/bin/activate && pip install -r requirements.txt`
(or `conda env create -f environment.yml`). Single experiments: `python train.py --config <config> --out runs/<name>` and
`python evaluate.py --config <config> --policy rl|greedy|perimeter|random --model <model.pt> --out <file>`.

Reproducibility: every run is fully defined by a config file (`config_*.yaml`) + command-line options, uses fixed
seeds (training seed in the config, evaluation `--seed 12345` = the same 30 test scenes for every method), and logs
every episode to `runs/<name>/log.csv` (copies of all logs are in `results/`).

## Trained models (`models/`)
| File | What | Use |
|---|---|---|
| `pheno4d_lstm.pt` | RL agent, Pheno4D free camera, 700 episodes | `--config config_pheno4d.yaml` |
| `pheno4d_pretrained_lstm.pt` | same, with the supervised-pretrained encoder | `--config config_pheno4d.yaml` |
| `farmbot_high_lstm.pt` / `farmbot_low_lstm.pt` | FarmBot, camera kept high / low-reach | `config_farmbot.yaml` / `config_farmbot_low.yaml` |
| `farmbot_full_lstm.pt` | FarmBot low-reach, full-plant reward | `config_farmbot_full.yaml` |
| `pretrained_encoder.pt` | supervised-pretrained CNN encoder | `train.py --pretrained` |

Example: `cd nbv_rl && python evaluate.py --config config_farmbot_low.yaml --policy rl --model ../models/farmbot_low_lstm.pt --out results/farmbot_low_lstm`
(needs the scaled Pheno4D plants, see DATA.md).

ROS 2 demo: see `ros2_ws/src/farmbot_nbv/README.md`
(`colcon build --packages-select farmbot_nbv && ros2 launch farmbot_nbv nbv_demo.launch.py`).
## Demo video
**[`media/farmbot_rviz_demo.mp4`](media/farmbot_rviz_demo.mp4)** (1 min 41 s, recorded in RViz on macOS)

The trained RL agent (`models/farmbot_low_lstm.pt`, low-reach FarmBot) scans 4 held-out Pheno4D test plants
(scaled to 30-50 cm) on test scene 14. Each policy action becomes a camera pose, and closed-form inverse
kinematics turns it into the FarmBot's joints (gantry x, y, z and the pan and tilt servos).

* faint green / brown = the true plants (leaves / stem); bright = what the camera has discovered so far
* blue line = camera path; yellow pyramid = the camera's field of view
* text = policy, step and leaf / stem coverage: it reaches **94 % of the leaves and 94 % of the stem in 400 views**
  (greedy information gain on the same scene: 79 % / 64 %)

Replay it yourself: `ros2 launch farmbot_nbv nbv_demo.launch.py` (see `ros2_ws/src/farmbot_nbv/README.md`).

## Getting the real plants (Pheno4D): step by step
The code runs without it (demo plants), but every real result uses Pheno4D. It is free for research but has no
redistribution licence, so it is not included here.

1. **Download.** Open https://www.ipb.uni-bonn.de/data/pheno4d/ (University of Bonn) and download the maize and the
   tomato point clouds. Unzip everything into one folder, e.g. `~/Pheno4D/`. Sub-folders are fine.
2. **Check.** The labelled scans have `_a` in their name, e.g. `M01_0313_a.txt` or `M01_0313_a.xyz`
   (M = maize, T = tomato, then the scan date). Only these are used; unlabelled scans are ignored.
3. **Convert** (from `nbv_rl/`, with the Python environment active):
   ```bash
   python tools/convert_pheno4d.py --src ~/Pheno4D --out data/pheno4d                 # 5 mm voxels, ~5 min
   python tools/scale_pheno4d.py  --src data/pheno4d --out data/pheno4d_farmbot        # FarmBot only, ~10 min
   ```
   The first command writes one `.npz` per labelled scan (stem / leaf voxels + how much of each can be seen from
   outside). The second resizes them to the 30-50 cm plants of the physical FarmBot test (seedlings with fewer
   than 100 leaf voxels are left out of the experiments).
4. **Run.** `bash run.sh` now finds `nbv_rl/data/pheno4d/` and runs the smoke test on the real held-out test plants
   (M06, M07, T06, T07) instead of the demo plants. All other commands (`train.py`, `evaluate.py`,
   `run_partb.sh`) read the same folders through the config files (`pheno4d_dir`).

Other data: the **synthetic pepper plants** for the Part A reproduction come from the authors' code
([zengxyu/vpp-learning](https://github.com/zengxyu/vpp-learning)); convert with `tools/convert_plants.py`.
Sources, licences and the train / test split: [`nbv_rl/DATA.md`](nbv_rl/DATA.md).

## Credits
Method and original code: X. Zeng, T. Zaenker, M. Bennewitz (University of Bonn).
This repository is an independent re-implementation for coursework and research.
