# Low-reach FarmBot: paper reward vs. full-plant reward  (final step, 30 test episodes each)

Reference for the tests: **Paper reward (leaf 200, stem 1)**

| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |
|---|---|---|---|---|---|---|---|---|
| Paper reward (leaf 200, stem 1) | 0.919 ± 0.085 | 0.932 | [0.888, 0.950] | 0.916 ± 0.119 | — | — | — | — |
| Full-plant reward | 0.914 ± 0.048 | 0.926 | [0.897, 0.932] | 0.883 ± 0.095 | -0.005 | 16/30 | 0.309 | paired Wilcoxon |
| Full-plant reward, eps 0 | 0.880 ± 0.194 | 0.954 | [0.809, 0.950] | 0.865 ± 0.231 | -0.039 | 17/30 | 0.935 | paired Wilcoxon |
| Greedy NBV | 0.897 ± 0.063 | 0.905 | [0.874, 0.920] | 0.873 ± 0.082 | -0.022 | 10/30 | 0.0327 | paired Wilcoxon |

p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the reference (paired runs face identical scenes).
