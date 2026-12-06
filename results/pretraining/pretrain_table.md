# Supervised-pretrained encoder vs. from scratch  (final step, 30 test episodes each)

Reference for the tests: **from scratch**

| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |
|---|---|---|---|---|---|---|---|---|
| from scratch | 0.828 ± 0.088 | 0.844 | [0.796, 0.860] | 0.788 ± 0.122 | — | — | — | — |
| pretrained encoder | 0.860 ± 0.117 | 0.894 | [0.817, 0.902] | 0.854 ± 0.140 | +0.032 | 19/30 | 0.0699 | paired Wilcoxon |

p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the reference (paired runs face identical scenes).
