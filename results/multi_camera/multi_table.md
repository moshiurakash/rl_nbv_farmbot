# 3-camera training, tested with 1 camera  (final step, 30 test episodes each)

Reference for the tests: **1 camera (LSTM)**

| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |
|---|---|---|---|---|---|---|---|---|
| 1 camera (LSTM) | 0.828 ± 0.088 | 0.844 | [0.796, 0.860] | 0.788 ± 0.122 | — | — | — | — |
| 3 cameras (LSTM) | 0.653 ± 0.148 | 0.655 | [0.599, 0.707] | 0.596 ± 0.198 | -0.175 | 2/30 | 2.05e-07 | paired Wilcoxon |
| Greedy NBV | 0.828 ± 0.056 | 0.825 | [0.808, 0.849] | 0.769 ± 0.092 | +0.000 | 14/30 | 0.935 | paired Wilcoxon |

p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the reference (paired runs face identical scenes).
