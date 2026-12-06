Travel and scan time (FarmBot model: x/y 0.1 m/s, z 0.05 m/s, axes simultaneous, 1.0 s per view, 0.25 s per servo-only step; speeds are placeholders)

| Method | views | final leaf cov. | travel (m) | m / view | scan time (min) | cov. @ 1 min | cov. @ 2 min | cov. @ 5 min | cov. @ 10 min | time to 30% (min) | time to 50% (min) | time to 70% (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL | 400 | 0.919 | 29.5 | 0.074 | 13.1 | 0.247 | 0.388 | 0.644 | 0.876 | 1.2 | 3.1 | 4.9 (29/30) |
| RL + shape prediction | 400 | 0.613 | 31.7 | 0.079 | 11.7 | 0.258 | 0.358 | 0.509 | 0.595 | 1.3 | 5.6 (27/30) | 10.0 (5/30) |
| Greedy | 400 | 0.897 | 32.8 | 0.082 | 13.1 | 0.216 | 0.357 | 0.554 | 0.782 | 1.5 | 4.0 | 7.7 |
