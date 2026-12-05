# RL Next-Best-View Planning for 3D Plant Reconstruction — from simulation to a FarmBot

**Md Moshiur Rahman** · CS 5325 Reinforcement Learning, Texas State University, Fall 2026

A PyTorch reproduction and extension of
*Zeng, Zaenker & Bennewitz, "Deep Reinforcement Learning for Next-Best-View Planning in Agricultural
Applications", ICRA 2022*: a Double-DQN agent with an LSTM memory moves an RGB-D camera to discover as
much of the plants (leaves = regions of interest) as possible in a limited number of views.

| Part | What | Where |
|---|---|---|
| A | Reproduction of the paper's P3D experiment (synthetic pepper plants) | `nbv_rl/` (`config.yaml`), `docs/part_a/` |
| B | Real plants (Pheno4D maize + tomato scans), held-out test plants | `config_pheno4d.yaml` |
| B | Baselines: random, perimeter (fixed orbit), greedy information gain, fixed 4-view routine | `nbv/baselines.py`, `tools/four_view.py` |
| B | Memory ablation: LSTM vs GRU vs Transformer vs frame stacking | `train.py --memory ...` |
| B | Multi-camera training (3 cameras share map + policy), tested with 1 camera | `train.py --agents 3`, `nbv/multi.py` |
| B | Supervised pretraining of the CNN encoder, transferred to RL | `tools/make_pretrain_data.py`, `tools/pretrain_encoder.py` |
| B | FarmBot gantry + 2-DOF pan-tilt camera (high-only and low-reach z-axis), plants scaled to the physical test size | `config_farmbot*.yaml`, `tools/scale_pheno4d.py` |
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
results/                tables and figures
docs/part_a/            Part A proposal, paper summary, talk
```

## Install
```bash
cd nbv_rl
python3 -m venv nbv_env && source nbv_env/bin/activate && pip install -r requirements.txt
# or: conda env create -f environment.yml && conda activate nbv_rl
```
Data: see [`nbv_rl/DATA.md`](nbv_rl/DATA.md) (download Pheno4D, then one conversion command).

## One-command runs (from `nbv_rl/`)
| Command | What | Time (laptop CPU) |
|---|---|---|
| `bash run_quick.sh` | smoke test of the whole pipeline: toy training, RL + greedy + random evaluation, table | ~5-15 min |
| `bash run_partb.sh` | **all Part B experiments**: 8 training runs + all evaluations + tables (resumable; `status` shows progress) | ~3 days |
| `bash make_tables.sh` | rebuild every table/figure from saved evaluations | seconds |

Reproducibility: every run is fully defined by a config file (`config_*.yaml`) + command-line options, uses fixed
seeds (training seed in the config, evaluation `--seed 12345` = the same 30 test scenes for every method), and logs
every episode to `runs/<name>/log.csv`.

ROS 2 demo: see `ros2_ws/src/farmbot_nbv/README.md`
(`colcon build --packages-select farmbot_nbv && ros2 launch farmbot_nbv nbv_demo.launch.py`).

## Data (not included, see DATA.md)
* **Pheno4D** (Schunck et al., PLOS ONE 2021, doi:10.1371/journal.pone.0256340) — download from the
  University of Bonn ([ipb.uni-bonn.de/data/pheno4d](https://www.ipb.uni-bonn.de/data/pheno4d/)) and convert
  with `tools/convert_pheno4d.py`. The converted voxel files are not redistributed here.
* **Synthetic pepper plants** for the Part A reproduction come from the authors' code
  ([zengxyu/vpp-learning](https://github.com/zengxyu/vpp-learning)); convert with `tools/convert_plants.py`.

## Credits
Method and original code: X. Zeng, T. Zaenker, M. Bennewitz (University of Bonn).
This repository is an independent re-implementation for coursework and research.
