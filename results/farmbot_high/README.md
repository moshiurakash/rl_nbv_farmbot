# FarmBot gantry, camera above the plants (`config_farmbot.yaml`)

2 m x 1 m bed, 4 Pheno4D test plants scaled to 30-50 cm, camera z >= 50 cm, pan-tilt looking 20-85 deg down.
30 test scenes (seed 12345), 400 views; RL evaluated with eps = 0.15 (paper protocol) unless noted.

| file | content |
|---|---|
| `farmbot_table.md`, `farmbot_coverage.png` | leaf / stem coverage per method, paired Wilcoxon vs. RL |
| `farmbot_training.png`, `farmbot_log.csv` | training curve (700 episodes) |
| `farmbot_travel.md`, `farmbot_travel.png` | gantry travel and scan time (`tools/travel.py`; speeds are placeholders) |
| `paths/*.npz` | re-evaluation that saves every camera path (`pos`), incl. RL with eps = 0 |

Key findings
* Greedy information gain ends higher (0.796 vs 0.722 leaf, p < 0.001), but RL is ahead for the first
  ~200 views and for the first ~9 min of modelled scan time.
* The 4-snapshots-per-plant routine reaches 0.31 leaf coverage (11.8 m travel); RL reaches that in ~30 views.
* RL without exploration (eps = 0) is worse (0.608): the deterministic LSTM policy falls into loops
  (only 25 % distinct positions, 82 % of views 200-400 add nothing), so eps = 0.15 at test time is not just a
  handicap but helps the policy escape loops.
