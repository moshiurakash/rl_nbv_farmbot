# FarmBot gantry, low-reach z-axis (`config_farmbot_low.yaml`)

Same bed and plants as `farmbot_high/` (2 m x 1 m, 4 Pheno4D test plants scaled to 30-50 cm), but the camera can
go down to 10 cm above the soil (never inside a plant's footprint below its top) and tilt 0-85 deg down.
30 test scenes (seed 12345), 400 views, RL with eps = 0.15.

| Policy | leaf coverage | stem coverage | vs. RL |
|---|---|---|---|
| **RL (LSTM)** | **0.919 ± 0.085** | **0.916** | — |
| Greedy information gain | 0.897 ± 0.063 | 0.873 | -0.022, p = 0.033 (paired Wilcoxon), RL wins 20/30 |
| 4 views per plant (16 snapshots) | 0.409 | 0.313 | RL matches it after a median of 57 views |
| RL, high-only gantry (`farmbot_high/`) | 0.722 | 0.577 | -0.197 (Mann-Whitney) |

Coverage per view (RL / greedy): 50 views 0.35 / 0.32, 100 views 0.52 / 0.45, 200 views 0.75 / 0.64, 400 views 0.92 / 0.90.
Scan time (placeholder FarmBot speeds, `farmbot_low_travel.md`): coverage at 5 min 0.64 vs 0.55, 70 % reached after
4.9 vs 7.7 min, travel 29.5 vs 32.8 m.

Note: coverage is measured against an estimate of the observable voxels, so 2 of 30 scenes slightly exceed 1.0.
