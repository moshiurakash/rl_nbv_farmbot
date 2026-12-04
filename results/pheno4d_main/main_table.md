# Pheno4D test plants: RL vs. baselines  (final step, 30 test episodes each)

Reference for the tests: **RL (LSTM)**

| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |
|---|---|---|---|---|---|---|---|---|
| RL (LSTM) | 0.828 ± 0.088 | 0.844 | [0.796, 0.860] | 0.788 ± 0.122 | — | — | — | — |
| RL on training plants | 0.795 ± 0.126 | 0.838 | [0.749, 0.841] | 0.729 ± 0.161 | -0.033 | — | 0.34 | Mann-Whitney |
| Greedy NBV | 0.828 ± 0.056 | 0.825 | [0.808, 0.849] | 0.769 ± 0.092 | +0.000 | 14/30 | 0.935 | paired Wilcoxon |
| Perimeter | 0.696 ± 0.082 | 0.709 | [0.666, 0.726] | 0.626 ± 0.126 | -0.132 | — | 2.49e-06 | Mann-Whitney |
| Random | 0.362 ± 0.199 | 0.366 | [0.290, 0.434] | 0.337 ± 0.198 | -0.466 | — | 4.08e-11 | Mann-Whitney |

p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the reference (paired runs face identical scenes).
