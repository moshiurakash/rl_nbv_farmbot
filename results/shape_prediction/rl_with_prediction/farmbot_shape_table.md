# Low-reach FarmBot: RL with plant shape prediction  (final step, 30 test episodes each)

Reference for the tests: **RL (LSTM)**

| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |
|---|---|---|---|---|---|---|---|---|
| RL (LSTM) | 0.919 ± 0.085 | 0.932 | [0.888, 0.950] | 0.916 ± 0.119 | — | — | — | — |
| RL + shape prediction | 0.613 ± 0.078 | 0.610 | [0.584, 0.641] | 0.484 ± 0.113 | -0.306 | 0/30 | 1.86e-09 | paired Wilcoxon |
| Greedy NBV | 0.897 ± 0.063 | 0.905 | [0.874, 0.920] | 0.873 ± 0.082 | -0.022 | 10/30 | 0.0327 | paired Wilcoxon |

p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the reference (paired runs face identical scenes).
