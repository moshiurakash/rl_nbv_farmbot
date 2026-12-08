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
```bash
git clone https://github.com/moshiurakash/rl_nbv_farmbot.git && cd rl_nbv_farmbot
bash run.sh
```
`run.sh` (about 15-20 min on a laptop CPU, Python 3.10+):
1. sets up Python: uses `python3` if it already has the packages, otherwise creates `.venv/` and installs
   `nbv_rl/requirements.txt` (exact versions used; falls back to current versions if they are not available);
2. **rebuilds every table and figure of the report** from the saved evaluations in `results/` -> `results_rebuilt/`;
3. **runs the pipeline end to end** (smoke test): trains a small agent for 10 episodes, then evaluates it, the
   greedy and random baselines and the shipped trained agent (`models/pheno4d_lstm.pt`) on 3 scenes -> `nbv_rl/results_quick/`.
   It uses the real Pheno4D scans if `nbv_rl/data/pheno4d/` exists, otherwise it generates simple procedural
   demo plants, so it runs **without any download** (numbers on demo plants only show that the code works).

| Command | What | Time (laptop CPU) |
|---|---|---|
| `bash run.sh` | setup + all report tables + end-to-end smoke test | ~15-20 min |
| `bash run.sh tables` | only rebuild the report tables and figures from `results/` | ~1 min |
| `bash run.sh full` | **every Part B experiment from scratch** (12 training runs + evaluations; needs Pheno4D) | ~4 days |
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

## Data (not included, see DATA.md)
* **Pheno4D** (Schunck et al., PLOS ONE 2021, doi:10.1371/journal.pone.0256340) — download from the
  University of Bonn ([ipb.uni-bonn.de/data/pheno4d](https://www.ipb.uni-bonn.de/data/pheno4d/)) and convert
  with `tools/convert_pheno4d.py`. The converted voxel files are not redistributed here.
* **Synthetic pepper plants** for the Part A reproduction come from the authors' code
  ([zengxyu/vpp-learning](https://github.com/zengxyu/vpp-learning)); convert with `tools/convert_plants.py`.

## Credits
Method and original code: X. Zeng, T. Zaenker, M. Bennewitz (University of Bonn).
This repository is an independent re-implementation for coursework and research.
