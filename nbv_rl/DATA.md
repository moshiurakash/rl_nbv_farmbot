# Data, licences and provenance

| Asset | Source | Licence / terms | In this repo? |
|---|---|---|---|
| Pheno4D point clouds (7 maize + 7 tomato plants, daily scans) | Schunck et al., "Pheno4D: A spatio-temporal dataset of maize and tomato plant point clouds for phenotyping and advanced plant analysis", PLOS ONE 16(8): e0256340, 2021. https://www.ipb.uni-bonn.de/data/pheno4d/ | Free for research; please cite the paper. No redistribution licence is stated, so the data are **not** included | No — download and convert (below) |
| Synthetic pepper plants (Part A reproduction) | Zeng, Zaenker & Bennewitz, ICRA 2022, code: https://github.com/zengxyu/vpp-learning | See that repository | No — convert with `tools/convert_plants.py` |
| Pretrained CNN encoder (`data/pretrain/encoder.pt`) | Trained here (`tools/pretrain_encoder.py`) on labels generated from the Pheno4D **training** plants only | Our own weights | Added with the final results |
| Trained RL agents (`models/*.pt`) | Trained here with `run_partb.sh` | Our own weights | Added with the final results |

No external pretrained weights are used. All networks start from random initialisation (fixed seeds in the configs),
except the pretraining experiment, which starts from the encoder above.

## Preparing the data: step by step
The code runs without it (demo plants), but every real result uses Pheno4D. It is free for research but has no
redistribution licence, so it is not included here.

1. **Download.** Open https://www.ipb.uni-bonn.de/data/pheno4d/ (University of Bonn) and download the maize and the
   tomato point clouds. Unzip everything into one folder, e.g. `~/Pheno4D/`. Sub-folders are fine.
2. **Check.** The labelled scans have `_a` in their name, e.g. `M01_0313_a.txt` or `M01_0313_a.xyz`
   (M = maize, T = tomato, then the scan date). Only these are used; unlabelled scans are ignored.
3. **Convert** (from `nbv_rl/`, with the Python environment active):
   ```bash
   python tools/convert_pheno4d.py --src ~/Pheno4D --out data/pheno4d                 # 5 mm voxels, ~5 min
   python tools/scale_pheno4d.py  --src data/pheno4d --out data/pheno4d_farmbot        # FarmBot only, ~10 min
   ```
   The first command writes one `.npz` per labelled scan (stem / leaf voxels + how much of each can be seen from
   outside). The second resizes them to the 30-50 cm plants of the physical FarmBot test (seedlings with fewer
   than 100 leaf voxels are left out of the experiments).
4. **Run.** `bash run.sh` now finds `nbv_rl/data/pheno4d/` and runs the smoke test on the real held-out test plants
   (M06, M07, T06, T07) instead of the demo plants. All other commands (`train.py`, `evaluate.py`,
   `run_partb.sh`) read the same folders through the config files (`pheno4d_dir`).

5. **(optional) Supervised pretraining data + encoder** (already trained: `models/pretrained_encoder.pt`):
   ```bash
   python tools/make_pretrain_data.py --episodes 40 --worker 0
   python tools/pretrain_encoder.py
   ```

## Split (no plant appears in both)
* train: M01-M05, T01-T05 (63 scans after removing seedlings with < 100 leaf voxels)
* test : M06, M07, T06, T07 (26 scans)

## Labels
Leaves = region of interest (ROI); stem = occupied. For maize the per-leaf "tip" label column is used and the stem
is the thinnest, most vertical labelled part (see `maize_labels()` in `tools/convert_pheno4d.py`).
