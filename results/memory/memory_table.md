# Memory module (Pheno4D, free camera)  (final step, 30 test episodes each)

Reference for the tests: **LSTM**

| Policy | ROI cov. mean ± std | median | 95% CI | occupied cov. | Δ ROI vs ref | wins | p-value | test |
|---|---|---|---|---|---|---|---|---|
| LSTM | 0.828 ± 0.088 | 0.844 | [0.796, 0.860] | 0.788 ± 0.122 | — | — | — | — |
| GRU | 0.766 ± 0.123 | 0.787 | [0.721, 0.811] | 0.700 ± 0.179 | -0.062 | 10/30 | 0.00219 | paired Wilcoxon |
| Transformer | 0.708 ± 0.138 | 0.727 | [0.658, 0.758] | 0.645 ± 0.188 | -0.120 | 6/30 | 0.000232 | paired Wilcoxon |
| Stack | 0.651 ± 0.164 | 0.664 | [0.591, 0.710] | 0.610 ± 0.186 | -0.177 | 3/30 | 1.68e-06 | paired Wilcoxon |
| Greedy NBV | 0.828 ± 0.056 | 0.825 | [0.808, 0.849] | 0.769 ± 0.092 | +0.000 | 14/30 | 0.935 | paired Wilcoxon |

p < 0.05: the difference is unlikely to be chance. wins = scenes where this policy beat the reference (paired runs face identical scenes).
