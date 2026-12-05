#!/bin/bash
# Rebuild every results table and figure from the saved evaluations (seconds, no training).
#     bash make_tables.sh            # reads results_partb/*.npz and runs/*/log.csv
cd "$(dirname "$0")"
R=${R:-results_partb}
python tools/compare.py --out $R/main --title "Pheno4D test plants: RL vs. baselines" --ref "RL (LSTM)" \
  --unpaired "RL on training plants" \
  --eval "RL (LSTM)=$R/lstm.npz" "RL on training plants=$R/lstm_trainplants.npz" "Greedy NBV=$R/greedy.npz" \
         "Perimeter=$R/perimeter.npz" "Random=$R/random.npz" --logs "LSTM=runs/pheno4d/log.csv"
python tools/compare.py --out $R/memory --title "Memory type (Pheno4D test plants)" --ref "LSTM" \
  --eval "LSTM=$R/lstm.npz" "GRU=$R/gru.npz" "Transformer=$R/transformer.npz" "Frame stack=$R/stack.npz" "Greedy NBV=$R/greedy.npz" \
  --logs "LSTM=runs/pheno4d/log.csv" "GRU=runs/p4d_gru/log.csv" "Transformer=runs/p4d_transformer/log.csv" "Frame stack=runs/p4d_stack/log.csv"
python tools/compare.py --out $R/multi --title "3-camera training, tested with 1 camera" --ref "1 camera (LSTM)" \
  --eval "1 camera (LSTM)=$R/lstm.npz" "3 cameras (LSTM)=$R/multi3.npz" "Greedy NBV=$R/greedy.npz" \
  --logs "1 camera=runs/pheno4d/log.csv" "3 cameras=runs/p4d_multi3/log.csv"
python tools/compare.py --out $R/pretrain --title "Supervised-pretrained encoder vs. from scratch" --ref "from scratch" \
  --eval "from scratch=$R/lstm.npz" "pretrained encoder=$R/pretrained.npz" \
  --logs "from scratch=runs/pheno4d/log.csv" "pretrained encoder=runs/p4d_pretrained/log.csv"
python tools/compare.py --out $R/farmbot --title "FarmBot gantry, camera above the plants" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$R/farmbot_lstm.npz" "Greedy NBV=$R/farmbot_greedy.npz" "Perimeter=$R/farmbot_perimeter.npz" \
         "Random=$R/farmbot_random.npz" "4 views per plant=$R/farmbot_fourview.npz"
python tools/compare.py --out $R/farmbot_low --title "FarmBot, low-reach z-axis" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$R/farmbot_low_lstm.npz" "Greedy NBV=$R/farmbot_low_greedy.npz" "4 views per plant=$R/farmbot_low_fourview.npz" \
         "RL, high-only gantry=$R/farmbot_lstm.npz" \
  --logs "high-only gantry=runs/farmbot/log.csv" "low-reach gantry=runs/farmbot_low/log.csv"
# travel distance / scan time (needs camera paths: evaluate.py saves 'pos' since Dec 5; the high-only
# gantry was re-evaluated with paths into $R/paths/, incl. the RL agent without exploration, eps = 0)
P=$R/paths
python tools/travel.py --out $R/farmbot_travel \
  --runs "RL (eps 0.15)=$P/farmbot_lstm.npz" "RL (eps 0)=$P/farmbot_lstm_eps0.npz" "Greedy=$P/farmbot_greedy.npz" \
         "Perimeter=$P/farmbot_perimeter.npz" "Random=$P/farmbot_random.npz" "4-view=$R/farmbot_fourview.npz"
[ -f $R/farmbot_low_lstm.npz ] && python tools/travel.py --out $R/farmbot_low_travel \
  --runs "RL=$R/farmbot_low_lstm.npz" "Greedy=$R/farmbot_low_greedy.npz" "4-view=$R/farmbot_low_fourview.npz"
echo "tables and figures -> $R/"
