# Data, licences and provenance

| Asset | Source | Licence / terms | In this repo? |
|---|---|---|---|
| Pheno4D point clouds (7 maize + 7 tomato plants, daily scans) | Schunck et al., "Pheno4D: A spatio-temporal dataset of maize and tomato plant point clouds for phenotyping and advanced plant analysis", PLOS ONE 16(8): e0256340, 2021. https://www.ipb.uni-bonn.de/data/pheno4d/ | Free for research; please cite the paper. No redistribution licence is stated, so the data are **not** included | No — download and convert (below) |
| Synthetic pepper plants (Part A reproduction) | Zeng, Zaenker & Bennewitz, ICRA 2022, code: https://github.com/zengxyu/vpp-learning | See that repository | No — convert with `tools/convert_plants.py` |
| Pretrained CNN encoder (`data/pretrain/encoder.pt`) | Trained here (`tools/pretrain_encoder.py`) on labels generated from the Pheno4D **training** plants only | Our own weights | Added with the final results |
| Trained RL agents (`models/*.pt`) | Trained here with `run_partb.sh` | Our own weights | Added with the final results |

No external pretrained weights are used. All networks start from random initialisation (fixed seeds in the configs),
except the pretraining experiment, which starts from the encoder above.

## Preparing the data
```bash
# 1. Pheno4D: download the labelled scans (the *_a.txt files) from the link above, then
python tools/convert_pheno4d.py --src /path/to/Pheno4D --out data/pheno4d          # 5 mm voxels, ~5 min
# 2. FarmBot experiments: plants scaled to the size of the physical test plants (30-50 cm)
python tools/scale_pheno4d.py --src data/pheno4d --out data/pheno4d_farmbot          # ~10 min
# 3. (optional) supervised pretraining data + encoder
python tools/make_pretrain_data.py --episodes 40 --worker 0
python tools/pretrain_encoder.py
```

## Split (no plant appears in both)
* train: M01-M05, T01-T05 (63 scans after removing seedlings with < 100 leaf voxels)
* test : M06, M07, T06, T07 (26 scans)

## Labels
Leaves = region of interest (ROI); stem = occupied. For maize the per-leaf "tip" label column is used and the stem
is the thinnest, most vertical labelled part (see `maize_labels()` in `tools/convert_pheno4d.py`).
