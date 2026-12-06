# Full-plant reward on the low-reach FarmBot (`config_farmbot_full.yaml`)

Same setup as `farmbot_low/`, only the reward changes: stem voxels worth as much as leaf voxels (200 instead of 1),
-2000 when an action reverses the previous one, -1000 when a view reveals no new plant voxel.
Paired with the paper-reward run on the same 30 test scenes.

| Leaf / stem coverage | 50 views | 100 views | 200 views | 400 views |
|---|---|---|---|---|
| Paper reward | 0.35 / 0.25 | 0.52 / 0.43 | 0.76 / 0.70 | 0.919 / 0.916 |
| **Full-plant reward** | **0.42 / 0.30** | **0.67 / 0.56** | **0.83 / 0.76** | 0.914 / 0.883 |
| p (paired Wilcoxon, leaf / stem) | 0.002 / 0.05 | 4e-5 / 0.002 | 0.015 / 0.07 | 0.31 / 0.14 |

* Much faster: +15 points leaf, +13 points stem at 100 views (better in 25/30 scenes); 70 % of the leaves after
  3.1 instead of 4.9 min modelled scan time. Same final coverage (no significant difference at 400 views).
* Dithering reduced, not eliminated: immediate back-and-forth moves 26 % -> 18 % of steps, distinct positions 49 % -> 58 %.
* Without random actions (eps 0) the policy now works (leaf 0.880, median 0.954) but a few scenes still fail (std 0.19).
