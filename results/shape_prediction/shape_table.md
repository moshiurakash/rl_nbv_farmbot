Plant shape prediction on the held-out TEST plants (30 scenes x 4 plants, 1 cm cells); U-Net from epoch 12, threshold 0.50 (tuned on validation)

| views | method | IoU | precision | recall | F1 |
|---|---|---|---|---|---|
| 1 | observed only | 0.035 | 1.000 | 0.035 | 0.068 |
| 1 | dilation (1 cm) | 0.089 | 0.624 | 0.094 | 0.163 |
| 1 | U-Net | 0.153 | 0.713 | 0.163 | 0.265 |
| 5 | observed only | 0.081 | 1.000 | 0.081 | 0.151 |
| 5 | dilation (1 cm) | 0.155 | 0.607 | 0.173 | 0.269 |
| 5 | U-Net | 0.234 | 0.759 | 0.253 | 0.379 |
| 10 | observed only | 0.131 | 1.000 | 0.131 | 0.231 |
| 10 | dilation (1 cm) | 0.225 | 0.602 | 0.264 | 0.367 |
| 10 | U-Net | 0.340 | 0.777 | 0.376 | 0.507 |
| 25 | observed only | 0.269 | 1.000 | 0.269 | 0.424 |
| 25 | dilation (1 cm) | 0.378 | 0.625 | 0.490 | 0.549 |
| 25 | U-Net | 0.562 | 0.820 | 0.640 | 0.719 |
| 50 | observed only | 0.407 | 1.000 | 0.407 | 0.579 |
| 50 | dilation (1 cm) | 0.514 | 0.676 | 0.682 | 0.679 |
| 50 | U-Net | 0.731 | 0.848 | 0.842 | 0.845 |
| 100 | observed only | 0.555 | 1.000 | 0.555 | 0.714 |
| 100 | dilation (1 cm) | 0.643 | 0.744 | 0.825 | 0.782 |
| 100 | U-Net | 0.838 | 0.903 | 0.922 | 0.912 |
| 200 | observed only | 0.719 | 1.000 | 0.719 | 0.837 |
| 200 | dilation (1 cm) | 0.805 | 0.864 | 0.922 | 0.892 |
| 200 | U-Net | 0.922 | 0.960 | 0.959 | 0.960 |
| 400 | observed only | 0.813 | 1.000 | 0.813 | 0.897 |
| 400 | dilation (1 cm) | 0.916 | 0.935 | 0.979 | 0.956 |
| 400 | U-Net | 0.979 | 0.985 | 0.994 | 0.989 |
