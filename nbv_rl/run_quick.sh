#!/bin/bash
# ------------------------------------------------------------------------------------------
# One-command SMOKE TEST of the whole pipeline (about 10-15 min on a laptop CPU).
#     bash run_quick.sh
# Converts nothing and trains only a toy agent: it checks that training, evaluation (RL +
# greedy + random baselines) and the comparison table all run on your machine.
# Needs data/pheno4d (see DATA.md). Output: results_quick/
# The real experiments: bash run_partb.sh (about 3 days); tables only: bash make_tables.sh
# ------------------------------------------------------------------------------------------
set -e
cd "$(dirname "$0")"
unset PYTHONPATH
P=config_pheno4d.yaml; Q=results_quick
mkdir -p $Q
python train.py --config $P --out runs/quick --episodes 10 --max-steps 100 --start-episodes 2
for pol in rl greedy random; do
  extra=""; [ $pol = rl ] && extra="--model runs/quick/model_10.pt"
  python evaluate.py --config $P --policy $pol $extra --episodes 3 --max-steps 100 --out $Q/$pol
done
python tools/compare.py --out $Q/quick --title "Smoke test (toy agent, 3 scenes)" --ref "RL (10 episodes)" \
  --eval "RL (10 episodes)=$Q/rl.npz" "Greedy NBV=$Q/greedy.npz" "Random=$Q/random.npz" --logs "RL=runs/quick/log.csv"
echo "Smoke test OK -> $Q/quick_table.md"
