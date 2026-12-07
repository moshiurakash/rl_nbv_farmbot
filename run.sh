#!/bin/bash
# ==========================================================================================
#  ONE COMMAND:   bash run.sh
#
#  1. sets up Python (uses the current python3 if it has the packages, else makes .venv and
#     installs nbv_rl/requirements.txt)
#  2. rebuilds every table and figure of the report from the saved evaluations   -> results_rebuilt/
#  3. runs the whole pipeline end to end (smoke test): trains a small agent, evaluates it, the greedy and
#     random baselines and the shipped trained agent (models/pheno4d_lstm.pt), and writes a table
#     -> nbv_rl/results_quick/
#     Plants: the real Pheno4D scans if nbv_rl/data/pheno4d exists (see nbv_rl/DATA.md), otherwise
#     procedural demo plants generated on the fly (no download needed; numbers then mean nothing).
#  About 15-20 min on a laptop CPU.
#
#  Other modes:
#     bash run.sh tables   only step 2 (about 1 min)
#     bash run.sh full     every Part B experiment from scratch (needs Pheno4D; about 4 days on one CPU)
# ==========================================================================================
set -e
cd "$(dirname "$0")"
ROOT=$(pwd)
MODE=${1:-check}
unset PYTHONPATH                                   # e.g. ROS 2 adds its own Python packages

# ---------------------------------------------------------------- 1. Python environment
PY=python3
if ! $PY -c "import torch, numpy, scipy, yaml, matplotlib" 2>/dev/null; then
  if [ ! -x .venv/bin/python ]; then
    echo "== setting up .venv (first run only, a few minutes)"
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -r nbv_rl/requirements.txt \
      || { echo "pinned versions not available for this Python; installing current versions";
           .venv/bin/pip install -q torch numpy scipy pyyaml matplotlib; }
  fi
  PY=$ROOT/.venv/bin/python
fi
echo "== Python: $($PY -c 'import sys, torch; print(sys.version.split()[0], "| torch", torch.__version__)')"
export PATH="$(dirname "$($PY -c 'import sys; print(sys.executable)')"):$PATH"
cd nbv_rl

# ---------------------------------------------------------------- modes
if [ "$MODE" = full ]; then
  exec bash run_partb.sh
fi

echo "== rebuilding all report tables and figures from results/"
bash tools/rebuild_tables.sh > /dev/null
echo "   -> results_rebuilt/ ($(ls ../results_rebuilt | wc -l) files)"
[ "$MODE" = tables ] && exit 0

# ---------------------------------------------------------------- 3. smoke test of the pipeline
if ls data/pheno4d/*.npz >/dev/null 2>&1; then
  CFG=config_pheno4d.yaml; PLANTS="real Pheno4D test plants"
else
  CFG=config_demo.yaml; PLANTS="procedural DEMO plants (download Pheno4D for real results, see DATA.md)"
  if ! ls data/demo_plants/*.npz >/dev/null 2>&1; then
    echo "== generating demo plants (about 2 min)"
    python tools/make_demo_plants.py --out data/demo_plants
  fi
fi
echo "== smoke test on $PLANTS"
Q=results_quick; mkdir -p $Q
python train.py --config $CFG --out runs/quick --episodes 10 --max-steps 100 --start-episodes 2 | tail -3
python evaluate.py --config $CFG --policy rl --model runs/quick/model_10.pt --episodes 3 --max-steps 100 --out $Q/rl | tail -1
TRAINED=""
if [ -f ../models/pheno4d_lstm.pt ]; then
  python evaluate.py --config $CFG --policy rl --model ../models/pheno4d_lstm.pt --episodes 3 --max-steps 100 --out $Q/trained | tail -1
  TRAINED="Trained agent (700 episodes)=$Q/trained.npz"
else
  echo "   (models/ not present: download it from https://github.com/moshiurakash/rl_nbv_farmbot/tree/main/models to include the trained agent)"
fi
python evaluate.py --config $CFG --policy greedy --episodes 3 --max-steps 100 --out $Q/greedy | tail -1
python evaluate.py --config $CFG --policy random --episodes 3 --max-steps 100 --out $Q/random | tail -1
REF="Toy agent (10 episodes)"; [ -n "$TRAINED" ] && REF="Trained agent (700 episodes)"
python tools/compare.py --out $Q/quick --title "Smoke test: 3 scenes x 100 views on $PLANTS" --ref "$REF" \
  --eval ${TRAINED:+"$TRAINED"} "Toy agent (10 episodes)=$Q/rl.npz" "Greedy NBV=$Q/greedy.npz" "Random=$Q/random.npz" \
  --logs "toy agent=runs/quick/log.csv" > /dev/null
echo
cat $Q/quick_table.md
echo
echo "Done. Report tables: results_rebuilt/   Smoke test: nbv_rl/results_quick/"
