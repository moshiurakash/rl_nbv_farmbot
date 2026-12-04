#!/usr/bin/env bash
# Full reproduction of the P3D experiments (paper Fig. 6, Fig. 7a, Table I).
# Run from this folder in macOS Terminal:   bash run_all.sh
# Training takes several hours; it is safe to stop it (Ctrl-C) and resume with
#   python train.py --out runs/main --resume runs/main/model_<N>.pt
set -e
cd "$(dirname "$0")"

# 1. Python environment (once)
if [ ! -d .venv ]; then
  python3 -m venv .venv
  ./.venv/bin/pip install --upgrade pip
  ./.venv/bin/pip install -r requirements.txt
fi
PY=./.venv/bin/python

# 2. Train (1000 episodes x 300 steps). caffeinate keeps the Mac awake while it runs.
caffeinate -i $PY train.py --out runs/main

# 3. Evaluate: 30 episodes x 400 steps each (paper Sec. V-B)
MODEL=runs/main/model_700.pt          # the authors evaluated their episode-700 checkpoint
[ -f "$MODEL" ] || MODEL=$(ls -t runs/main/model_*.pt | head -1)
$PY evaluate.py --policy rl        --model "$MODEL" --out results/rl_4plants
$PY evaluate.py --policy random                      --out results/random_4plants
$PY evaluate.py --policy perimeter                   --out results/perimeter_4plants
for n in 2 6 8; do                                   # Table I: generalisation to other plant counts
  $PY evaluate.py --policy rl --model "$MODEL" --num-plants $n --out results/rl_${n}plants
done

# 4. Figures
$PY plot.py --results results --log runs/main/log.csv
