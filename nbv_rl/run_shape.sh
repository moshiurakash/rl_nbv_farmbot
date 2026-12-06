#!/bin/bash
# ------------------------------------------------------------------------------------------
# RL with PLANT SHAPE PREDICTION channels on the low-reach FarmBot (config_farmbot_shape.yaml).
# Needs runs/shape/best.pt (the trained 3D U-Net). Waits until run_partb.sh and run_fullplant.sh
# have finished, then trains (700 episodes, ~10 h), evaluates and builds the comparison table.
# Resumable.
#
#     cd ~/Documents/"NBV RL"/nbv_rl && source nbv_env/bin/activate
#     bash run_shape.sh
# ------------------------------------------------------------------------------------------
cd "$(dirname "$0")"
unset PYTHONPATH
C=config_farmbot_shape.yaml
R=results_partb
mkdir -p "$R"
[ -f runs/shape/best.pt ] || { echo "runs/shape/best.pt missing (trained U-Net)"; exit 1; }

while pgrep -f "run_partb.sh|run_fullplant.sh" >/dev/null; do
  echo "$(date '+%a %H:%M')  another run is still going, waiting ..."
  sleep 600
done

latest_ckpt() { ls "$1"/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2; }
train() {
  local out=runs/$1 cfg=$2 last=$3; shift 3
  if [ -f "$out/model_$last.pt" ]; then echo "[done] training $out"; return 0; fi
  local ck; ck=$(latest_ckpt "$out")
  echo "=== training $out ==="
  caffeinate -i python train.py --config "$cfg" --out "$out" --episodes "$last" ${ck:+--resume "$ck"} "$@" || exit 1
}
evaluate() {
  local out=$R/$1 cfg=$2; shift 2
  if [ -f "$out.npz" ]; then echo "[done] evaluation $out"; return 0; fi
  echo "=== evaluating -> $out ==="
  caffeinate -i python evaluate.py --config "$cfg" --out "$out" "$@" || exit 1
}

train farmbot_shape $C 700
evaluate farmbot_shape_lstm $C --policy rl --model runs/farmbot_shape/model_700.pt

python tools/compare.py --out $R/farmbot_shape --title "Low-reach FarmBot: RL with plant shape prediction" \
  --ref "RL (LSTM)" \
  --eval "RL (LSTM)=$R/farmbot_low_lstm.npz" "RL + shape prediction=$R/farmbot_shape_lstm.npz" \
         "Greedy NBV=$R/farmbot_low_greedy.npz" \
  --logs "RL (LSTM)=runs/farmbot_low/log.csv" "RL + shape prediction=runs/farmbot_shape/log.csv"
python tools/travel.py --out $R/farmbot_shape_travel \
  --runs "RL=$R/farmbot_low_lstm.npz" "RL + shape prediction=$R/farmbot_shape_lstm.npz" "Greedy=$R/farmbot_low_greedy.npz"
echo "done -> $R/farmbot_shape_table.md"
