#!/bin/bash
# ------------------------------------------------------------------------------------------
# Full-plant reward ablation on the low-reach FarmBot (config_farmbot_full.yaml).
# Waits until run_partb.sh has finished, then trains (700 episodes, ~7.5 h), evaluates and
# builds the comparison table. Resumable like run_partb.sh.
#
#     cd ~/Documents/"NBV RL"/nbv_rl && source nbv_env/bin/activate
#     bash run_fullplant.sh
# ------------------------------------------------------------------------------------------
cd "$(dirname "$0")"
unset PYTHONPATH
C=config_farmbot_full.yaml
R=results_partb
mkdir -p "$R"

while pgrep -f "run_partb.sh" >/dev/null; do               # do not compete with the running queue
  echo "$(date '+%a %H:%M')  run_partb.sh is still running, waiting ..."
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

train farmbot_full $C 700
evaluate farmbot_full_lstm      $C --policy rl --model runs/farmbot_full/model_700.pt
evaluate farmbot_full_lstm_eps0 $C --policy rl --model runs/farmbot_full/model_700.pt --epsilon 0

python tools/compare.py --out $R/farmbot_full --title "Low-reach FarmBot: paper reward vs. full-plant reward" \
  --ref "Paper reward (leaf 200, stem 1)" \
  --eval "Paper reward (leaf 200, stem 1)=$R/farmbot_low_lstm.npz" "Full-plant reward=$R/farmbot_full_lstm.npz" \
         "Full-plant reward, eps 0=$R/farmbot_full_lstm_eps0.npz" "Greedy NBV=$R/farmbot_low_greedy.npz" \
  --logs "paper reward=runs/farmbot_low/log.csv" "full-plant reward=runs/farmbot_full/log.csv"
python tools/travel.py --out $R/farmbot_full_travel \
  --runs "Paper reward=$R/farmbot_low_lstm.npz" "Full-plant reward=$R/farmbot_full_lstm.npz" \
         "Full-plant, eps 0=$R/farmbot_full_lstm_eps0.npz" "Greedy=$R/farmbot_low_greedy.npz"
echo "done -> $R/farmbot_full_table.md"
