# FarmBot, low-reach z-axis  (final step, 30 test episodes each)

Reference for the tests: **RL (LSTM)**

| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |
|---|---|---|---|---|---|---|---|---|
| RL (LSTM) | 0.919 ± 0.085 | 0.932 | [0.888, 0.950] | 0.916 ± 0.119 | — | — | — | — |
| Greedy NBV | 0.897 ± 0.063 | 0.905 | [0.874, 0.920] | 0.873 ± 0.082 | -0.022 | 10/30 | 0.0327 | paired Wilcoxon |
| 4 views per plant | 0.409 ± 0.029 | 0.407 | [0.399, 0.420] | 0.313 ± 0.043 | -0.510 | 0/30 | 1.86e-09 | paired Wilcoxon |
| RL, high-only gantry | 0.722 ± 0.059 | 0.736 | [0.701, 0.744] | 0.577 ± 0.104 | -0.197 | — | 5.57e-10 | Mann-Whitney |

p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the reference (paired runs face identical scenes).
