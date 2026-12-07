#!/bin/bash
# ------------------------------------------------------------------------------------------
# Rebuild every table and figure of the report from the SAVED evaluations in ../results/
# (no data download, no training; about 1 minute). Output: ../results_rebuilt/
#     bash tools/rebuild_tables.sh          (run from nbv_rl/)
# Each table: mean +- std, median, 95 % CI, paired Wilcoxon (same 30 test scenes) or Mann-Whitney.
# ------------------------------------------------------------------------------------------
set -e
cd "$(dirname "$0")/.."
R=../results; O=../results_rebuilt
mkdir -p $O
M=$R/pheno4d_main; ME=$R/memory; H=$R/farmbot_high; L=$R/farmbot_low; F=$R/farmbot_full; S=$R/shape_prediction/rl_with_prediction

echo "== 1. Real plants (Pheno4D) vs. baselines"
python tools/compare.py --out $O/main --title "Pheno4D test plants: RL vs. baselines" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$M/lstm.npz" "Greedy NBV=$M/greedy.npz" "Perimeter=$M/perimeter.npz" "Random=$M/random.npz" \
         "RL on training plants=$M/lstm_trainplants.npz" --unpaired "RL on training plants" \
  --logs "RL (LSTM)=$M/pheno4d_log.csv"

echo "== 2. Memory ablation"
python tools/compare.py --out $O/memory --title "Memory module (Pheno4D)" --ref LSTM \
  --eval "LSTM=$M/lstm.npz" "GRU=$ME/gru.npz" "Transformer=$ME/transformer.npz" "Stack=$ME/stack.npz" "Greedy NBV=$M/greedy.npz" \
  --logs "LSTM=$M/pheno4d_log.csv" "GRU=$ME/gru_log.csv" "Transformer=$ME/transformer_log.csv" "Stack=$ME/stack_log.csv"

echo "== 3. Three cameras in training, one at test"
python tools/compare.py --out $O/multi --title "Multi-camera training, single-camera test" --ref "1 camera" \
  --eval "1 camera=$M/lstm.npz" "3 cameras in training=$R/multi_camera/multi3.npz" \
  --logs "1 camera=$M/pheno4d_log.csv" "3 cameras=$R/multi_camera/multi3_log.csv"

echo "== 4. Supervised pretraining"
python tools/compare.py --out $O/pretrain --title "Supervised-pretrained encoder vs. from scratch" --ref "from scratch" \
  --eval "from scratch=$M/lstm.npz" "pretrained encoder=$R/pretraining/pretrained.npz" \
  --logs "from scratch=$M/pheno4d_log.csv" "pretrained encoder=$R/pretraining/pretrained_log.csv"

echo "== 5. FarmBot, camera kept high"
python tools/compare.py --out $O/farmbot_high --title "FarmBot high-only gantry" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$H/farmbot_lstm.npz" "Greedy NBV=$H/farmbot_greedy.npz" "Perimeter=$H/farmbot_perimeter.npz" \
         "Random=$H/farmbot_random.npz" "4 views per plant=$H/farmbot_fourview.npz" --logs "RL=$H/farmbot_log.csv"

echo "== 6. FarmBot, low-reach"
python tools/compare.py --out $O/farmbot_low --title "FarmBot low-reach gantry" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$L/farmbot_low_lstm.npz" "Greedy NBV=$L/farmbot_low_greedy.npz" "4 views per plant=$L/farmbot_low_fourview.npz" \
         "RL, high-only gantry=$H/farmbot_lstm.npz" --unpaired "RL, high-only gantry" \
  --logs "high-only=$H/farmbot_log.csv" "low-reach=$L/farmbot_low_log.csv"

echo "== 7. Full-plant reward"
python tools/compare.py --out $O/farmbot_full --title "Paper reward vs. full-plant reward" --ref "Paper reward" \
  --eval "Paper reward=$L/farmbot_low_lstm.npz" "Full-plant reward=$F/farmbot_full_lstm.npz" \
         "Full-plant reward, eps 0=$F/farmbot_full_lstm_eps0.npz" "Greedy NBV=$L/farmbot_low_greedy.npz" \
  --logs "paper reward=$L/farmbot_low_log.csv" "full-plant reward=$F/farmbot_full_log.csv"

echo "== 8. RL with shape-prediction channels"
python tools/compare.py --out $O/farmbot_shape --title "RL with plant shape prediction" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$L/farmbot_low_lstm.npz" "RL + shape prediction=$S/farmbot_shape_lstm.npz" "Greedy NBV=$L/farmbot_low_greedy.npz" \
  --logs "RL (LSTM)=$L/farmbot_low_log.csv" "RL + shape prediction=$S/farmbot_shape_log.csv"

echo "== 9. Robot time and travel"
P=$H/paths
python tools/travel.py --out $O/farmbot_high_travel \
  --runs "RL (eps 0.15)=$P/farmbot_lstm.npz" "RL (eps 0)=$P/farmbot_lstm_eps0.npz" "Greedy=$P/farmbot_greedy.npz" \
         "Perimeter=$P/farmbot_perimeter.npz" "Random=$P/farmbot_random.npz" "4-view=$H/farmbot_fourview.npz"
python tools/travel.py --out $O/farmbot_low_travel \
  --runs "RL, paper reward=$L/farmbot_low_lstm.npz" "RL, full-plant reward=$F/farmbot_full_lstm.npz" \
         "Greedy=$L/farmbot_low_greedy.npz" "4-view=$L/farmbot_low_fourview.npz"

echo "All tables and figures -> $O/"
