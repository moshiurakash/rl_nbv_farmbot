Travel and scan time (FarmBot model: x/y 0.1 m/s, z 0.05 m/s, axes simultaneous, 1.0 s per view, 0.25 s per servo-only step; speeds are placeholders)

| Method | views | final leaf cov. | travel (m) | m / view | scan time (min) | cov. @ 1 min | cov. @ 2 min | cov. @ 5 min | cov. @ 10 min | time to 30% (min) | time to 50% (min) | time to 70% (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Paper reward | 400 | 0.919 | 29.5 | 0.074 | 13.1 | 0.247 | 0.388 | 0.644 | 0.876 | 1.2 | 3.1 | 4.9 (29/30) |
| Full-plant reward | 400 | 0.914 | 29.9 | 0.075 | 12.0 | 0.304 | 0.500 | 0.794 | 0.891 | 1.0 | 2.0 | 3.1 |
| Full-plant, eps 0 | 400 | 0.880 | 29.0 | 0.072 | 11.6 | 0.344 | 0.576 | 0.803 | 0.871 | 0.8 (29/30) | 1.6 (28/30) | 2.5 (26/30) |
| Greedy | 400 | 0.897 | 32.8 | 0.082 | 13.1 | 0.216 | 0.357 | 0.554 | 0.782 | 1.5 | 4.0 | 7.7 |
