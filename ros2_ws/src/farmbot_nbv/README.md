# farmbot_nbv — RL next-best-view demo on the FarmBot (ROS 2 Jazzy + RViz)

The FarmBot (gantry x/y/z + 2-DOF pan-tilt servo head + depth camera) replays an episode computed by the
RL next-best-view simulator (`nbv_rl`). The same chain as the paper's ROS experiment:

```
policy action  ->  camera pose  ->  FarmBot joints (closed-form IK, instead of MoveIt)  ->  robot moves
                                                                     -> newly seen leaf / stem voxels
```

What you see in RViz:
* the FarmBot model (`urdf/farmbot_nbv.urdf`) moving as the policy decides
* faint green / brown = the real plant (leaf / stem voxels, Pheno4D test plants): what exists
* bright green / brown = what the camera has discovered so far
* yellow pyramid = the camera's field of view; blue line = camera path
* white text = policy, step, leaf and stem coverage

## Build (once)

```bash
cd ~/Documents/"NBV RL"/farmbot_ws
colcon build --symlink-install --packages-select farmbot_nbv
source install/setup.zsh          # bash: source install/setup.bash
```

## Run

```bash
ros2 launch farmbot_nbv nbv_demo.launch.py                     # trained RL agent (demo.npz = farmbot_low_rl_ep14)
ros2 launch farmbot_nbv nbv_demo.launch.py rollout:=$PWD/src/farmbot_nbv/rollouts/farmbot_low_greedy_ep14.npz  # greedy, same scene
ros2 launch farmbot_nbv nbv_demo.launch.py rate:=6 loop:=false # faster, play once
ros2 launch farmbot_nbv nbv_demo.launch.py rollout:=/full/path/to/episode.npz
```

Shipped episodes (low-reach FarmBot, test scene 14, 400 views, 4 Pheno4D test plants scaled to 30-50 cm):
`farmbot_low_rl_ep14.npz` RL agent (eps 0.15 as in evaluation): leaf 0.945, stem 0.937;
`farmbot_low_greedy_ep14.npz` greedy information gain: leaf 0.789, stem 0.639.

## Make a new episode (in the nbv_rl folder, with its Python environment)

```bash
cd ~/Documents/"NBV RL"/nbv_rl && source nbv_env/bin/activate
python tools/export_rollout.py --config config_farmbot_low.yaml \
    --model runs/farmbot_low/model_700.pt --out rollouts/farmbot_low_rl.npz          # the trained agent
python tools/export_rollout.py --config config_farmbot_low.yaml --policy greedy \
    --out rollouts/farmbot_low_greedy.npz                                            # greedy baseline
```
`--episode N` picks another of the 30 evaluation scenes. The .npz needs only numpy, so ROS does not
need PyTorch. Copy it into `src/farmbot_nbv/rollouts/` (and rebuild) or pass it with `rollout:=`.

## Geometry (must match nbv_rl/tools/export_rollout.py)
* `base_link` = corner of the bed on the soil surface; RL voxel (i, j, k) -> (i, j, k) x 5 mm
* bed reach 2 m x 1 m (your farmbot_description README), carriage 1.25 m above the soil, z travels 0 - 1.1 m
  downward (placeholder until the real FarmBot is measured)
* plants: Pheno4D scaled to the physical test size (maize 32-48 cm, tomato 16-32 cm tall), see
  nbv_rl/tools/scale_pheno4d.py
* camera optical centre on the tilt axis, 0.11 m below the carriage at z = 0
* pan = yaw about the vertical, tilt > 0 = looking down; no roll
Checked: forward kinematics of this URDF reproduces the simulator's camera poses to < 1e-7 m.

## Not (yet) included — the full paper-style experiment
Gazebo physics, a simulated depth camera producing point clouds, OctoMap-style mapping from those
point clouds, and joint controllers (`gz_ros2_control`). Here the sensing is done by the RL simulator's
ray caster; ROS 2 executes and visualises the motion.
