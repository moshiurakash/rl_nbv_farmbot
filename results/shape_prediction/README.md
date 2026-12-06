# Plant shape prediction from partial scans (3D U-Net)

Question: from what the camera has seen so far, can a network predict the parts of the plant it has not
seen yet? (`tools/shape_data.py`, `tools/shape_train.py`, model in `nbv/shape.py`)

* Data: low-reach FarmBot (`config_farmbot_low.yaml`), camera driven by the trained RL agent (eps 0.15 / 0.5).
  Training: 120 episodes on the TRAINING plants, 5 280 samples (+ 480 validation, split by episode).
  Test: the 30 standard test scenes (held-out plants M06 M07 T06 T07), 960 samples.
* One sample = one plant, 40 x 40 x 52 cells of 1 cm: share of each cell seen as plant / seen free / unknown
  -> probability that the cell is plant. Small 3D U-Net (166 k parameters), BCE + Dice loss, 12 epochs on 2 CPU cores
  (~9 min / epoch); decision threshold tuned on validation (0.50).
* Baselines: observed only (what the scan gives), dilation (observed + unknown cells next to observed plant).

| views | observed only IoU | dilation IoU | **U-Net IoU** | U-Net precision / recall |
|---|---|---|---|---|
| 10 | 0.131 | 0.225 | **0.340** | 0.78 / 0.38 |
| 25 | 0.269 | 0.378 | **0.562** | 0.82 / 0.64 |
| 50 | 0.407 | 0.514 | **0.731** | 0.85 / 0.84 |
| 100 | 0.555 | 0.643 | **0.838** | 0.90 / 0.92 |
| 400 | 0.813 | 0.916 | **0.979** | 0.99 / 0.99 |

U-Net beats dilation in 25/30 (10 views) to 29/30 (50, 100 views) test scenes, paired Wilcoxon p < 1e-4.
**50 views + prediction (IoU 0.73) ~ 200 views without (0.72); 100 views + prediction (0.84) > 400 views without (0.81).**

Caveat: the target is every plant cell at 1 cm, including cells the camera can never fully see; part of the
gain is filling in partly seen cells. Plant positions are assumed known (true on the FarmBot).

Next step (`config_farmbot_shape.yaml`, `run_shape.sh`): give the prediction to the RL agent as 5 extra
observation channels (unknown voxels predicted to be plant, per ray segment).
