# FarmBot gantry, camera above the plants  (final step, 30 test episodes each)

Reference for the tests: **RL (LSTM)**

| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |
|---|---|---|---|---|---|---|---|---|
| RL (LSTM) | 0.722 ± 0.059 | 0.736 | [0.701, 0.744] | 0.577 ± 0.104 | — | — | — | — |
| Greedy NBV | 0.796 ± 0.030 | 0.795 | [0.786, 0.807] | 0.712 ± 0.080 | +0.074 | 28/30 | 9.31e-09 | paired Wilcoxon |
| Perimeter | 0.522 ± 0.104 | 0.528 | [0.484, 0.559] | 0.372 ± 0.150 | -0.200 | — | 1.41e-09 | Mann-Whitney |
| Random | 0.500 ± 0.157 | 0.508 | [0.443, 0.557] | 0.384 ± 0.146 | -0.222 | — | 1.1e-08 | Mann-Whitney |
| 4 views per plant | 0.313 ± 0.023 | 0.313 | [0.304, 0.322] | 0.202 ± 0.060 | -0.409 | 0/30 | 1.86e-09 | paired Wilcoxon |

p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the reference (paired runs face identical scenes).
