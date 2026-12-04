#!/bin/bash
# ------------------------------------------------------------------------------------------
# All Part B experiments, one after another (about 3 days on a MacBook).
#
#     cd ~/Documents/"NBV RL"/nbv_rl && source nbv_env/bin/activate
#     bash run_partb.sh                 # run everything
#     bash run_partb.sh status          # show what is done / missing
#
# Safe to stop and restart at any time (Ctrl-C, sleep, crash):
#   * a finished step is skipped (its output file exists)
#   * an interrupted training run continues from its newest checkpoint
# Every run trains 700 episodes (the checkpoint the paper evaluated), on Pheno4D, and is
# evaluated on the held-out test plants M06 M07 T06 T07 (30 episodes x 400 steps, seed 12345).
# ------------------------------------------------------------------------------------------
cd "$(dirname "$0")"
unset PYTHONPATH                        # ROS 2 adds its own Python packages; keep them out
P=config_pheno4d.yaml                   # free-flying camera, Pheno4D plants
F=config_farmbot.yaml                   # FarmBot gantry camera, Pheno4D plants
R=results_partb
mkdir -p "$R"

latest_ckpt() {   # newest runs/<name>/model_N.pt (by N)
  ls "$1"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2
}

train() {         # train NAME CONFIG LAST_EPISODE [extra train.py args]
  local out=runs/$1 cfg=$2 last=$3; shift 3
  if [ -f "$out/model_$last.pt" ]; then echo "[done] training $out"; return 0; fi
  local ck; ck=$(latest_ckpt "$out")
  echo "=== training $out ($*) ==="
  if [ -n "$ck" ]; then
    caffeinate -i python train.py --config "$cfg" --out "$out" --episodes "$last" --resume "$ck" "$@" || exit 1
  else
    caffeinate -i python train.py --config "$cfg" --out "$out" --episodes "$last" "$@" || exit 1
  fi
}

evaluate() {      # evaluate OUTNAME CONFIG [evaluate.py args]
  local out=$R/$1 cfg=$2; shift 2
  if [ -f "$out.npz" ]; then echo "[done] evaluation $out"; return 0; fi
  echo "=== evaluating -> $out ($*) ==="
  caffeinate -i python evaluate.py --config "$cfg" --out "$out" "$@" || exit 1
}

status() {
  for f in runs/pheno4d/model_700.pt runs/p4d_gru/model_700.pt runs/p4d_transformer/model_700.pt \
           runs/p4d_multi3/model_234.pt runs/farmbot/model_700.pt runs/farmbot_low/model_700.pt runs/p4d_stack/model_700.pt \
           runs/p4d_pretrained/model_700.pt; do
    if [ -f "$f" ]; then echo "  done     $f"; else echo "  missing  $f   (latest: $(latest_ckpt "$(dirname "$f")"))"; fi
  done
  ls "$R"/*.npz 2>/dev/null | sed 's/^/  result   /'
}
if [ "$1" = "status" ]; then status; exit 0; fi

# 1. Pheno4D with the paper's agent (LSTM): finish training, evaluate vs. all baselines --------
train pheno4d $P 700
evaluate lstm         $P --policy rl --model runs/pheno4d/model_700.pt
evaluate lstm_trainplants $P --policy rl --model runs/pheno4d/model_700.pt --split train
evaluate greedy       $P --policy greedy
evaluate perimeter    $P --policy perimeter
evaluate random       $P --policy random

# 2. Memory: GRU and Transformer instead of the LSTM ------------------------------------------
train p4d_gru $P 700 --memory gru
evaluate gru $P --policy rl --model runs/p4d_gru/model_700.pt
train p4d_transformer $P 700 --memory transformer --stack-len 16
evaluate transformer $P --policy rl --model runs/p4d_transformer/model_700.pt

# 3. Multi-camera training (3 cameras, shared map + policy), tested with ONE camera --------------
#    234 episodes x 3 cameras = same amount of experience (camera steps) as 700 single episodes
train p4d_multi3 $P 234 --agents 3
evaluate multi3 $P --policy rl --model runs/p4d_multi3/model_234.pt

# 4. FarmBot gantry camera --------------------------------------------------------------------
train farmbot $F 700
evaluate farmbot_lstm      $F --policy rl --model runs/farmbot/model_700.pt
evaluate farmbot_greedy    $F --policy greedy
evaluate farmbot_perimeter $F --policy perimeter
evaluate farmbot_random    $F --policy random

# 4b. FarmBot with low-reach z-axis + pan-tilt head (camera may come down BESIDE a plant) ----------
train farmbot_low config_farmbot_low.yaml 700
evaluate farmbot_low_lstm   config_farmbot_low.yaml --policy rl --model runs/farmbot_low/model_700.pt
evaluate farmbot_low_greedy config_farmbot_low.yaml --policy greedy
fourview() {      # fourview OUTNAME CONFIG [RL result]: the fixed 4-snapshots-per-plant routine
  if [ -f "$R/$1.npz" ]; then echo "[done] four-view $1"; return 0; fi
  python tools/four_view.py --config "$2" --out "$R/$1" ${3:+--rl "$3"} | tee "$R/$1.txt" || exit 1
}
fourview farmbot_low_fourview config_farmbot_low.yaml $R/farmbot_low_lstm.npz
fourview farmbot_fourview     $F $R/farmbot_lstm.npz

# 5. Frame stacking on Pheno4D (repeat of the pepper ablation) --------------------------------
train p4d_stack $P 700 --memory stack
evaluate stack $P --policy rl --model runs/p4d_stack/model_700.pt

# 6. Supervised-pretrained encoder (needs data/pretrain/encoder.pt) ----------------------------
if [ -f data/pretrain/encoder.pt ]; then
  train p4d_pretrained $P 700 --pretrained data/pretrain/encoder.pt
  evaluate pretrained $P --policy rl --model runs/p4d_pretrained/model_700.pt
else
  echo "[skip] pretrained run: data/pretrain/encoder.pt not found"
fi

# 7. Tables and figures -----------------------------------------------------------------------
python tools/compare.py --out $R/main --title "Pheno4D test plants: RL vs. baselines" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$R/lstm.npz" "Greedy NBV=$R/greedy.npz" "Perimeter=$R/perimeter.npz" "Random=$R/random.npz"
python tools/compare.py --out $R/memory --title "Memory type (Pheno4D test plants)" --ref "LSTM" \
  --eval "LSTM=$R/lstm.npz" "GRU=$R/gru.npz" "Transformer=$R/transformer.npz" "Stack=$R/stack.npz" \
  --logs "LSTM=runs/pheno4d/log.csv" "GRU=runs/p4d_gru/log.csv" "Transformer=runs/p4d_transformer/log.csv" "Stack=runs/p4d_stack/log.csv"
python tools/compare.py --out $R/multi --title "3-camera training, tested with 1 camera" --ref "1 camera (LSTM)" \
  --eval "1 camera (LSTM)=$R/lstm.npz" "3 cameras (LSTM)=$R/multi3.npz" \
  --logs "1 camera=runs/pheno4d/log.csv" "3 cameras=runs/p4d_multi3/log.csv"
python tools/compare.py --out $R/pretrain --title "Supervised-pretrained encoder vs. from scratch" --ref "from scratch" \
  --eval "from scratch=$R/lstm.npz" "pretrained encoder=$R/pretrained.npz" \
  --logs "from scratch=runs/pheno4d/log.csv" "pretrained encoder=runs/p4d_pretrained/log.csv"
python tools/compare.py --out $R/farmbot --title "FarmBot gantry camera (Pheno4D test plants)" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$R/farmbot_lstm.npz" "Greedy NBV=$R/farmbot_greedy.npz" "Perimeter=$R/farmbot_perimeter.npz" "Random=$R/farmbot_random.npz"
python tools/compare.py --out $R/farmbot_low --title "FarmBot, low-reach z-axis (Pheno4D test plants)" --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$R/farmbot_low_lstm.npz" "Greedy NBV=$R/farmbot_low_greedy.npz" "4 views per plant=$R/farmbot_low_fourview.npz" \
         "RL, high-only gantry=$R/farmbot_lstm.npz" "4 views, high-only gantry=$R/farmbot_fourview.npz" \
  --logs "high-only gantry=runs/farmbot/log.csv" "low-reach gantry=runs/farmbot_low/log.csv"
echo "All done. Tables and figures are in $R/"
