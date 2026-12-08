#!/bin/bash
# ==========================================================================================
#  ONE COMMAND:   bash run.sh
#
#  1. sets up Python (uses the current python3 if it has the packages, else makes .venv and
#     installs nbv_rl/requirements.txt)
#  2. rebuilds every table and figure of the report from the saved evaluations      -> results_rebuilt/
#  3. smoke test of the whole pipeline: trains a small agent, evaluates it, the shipped trained agent
#     (models/pheno4d_lstm.pt), greedy and random on 3 short scenes                  -> nbv_rl/results_quick/
#  4. RE-RUNS THE MAIN EXPERIMENT of the report: the trained agent and the greedy, perimeter and random
#     baselines on the same 30 test scenes (held-out Pheno4D plants, 400 views each, seed 12345),
#     with paired tests, and prints the new numbers next to the report's              -> results_reproduced/
#     (needs the converted Pheno4D plants in nbv_rl/data/pheno4d/ - included in the course ZIP, otherwise
#      see nbv_rl/DATA.md - and models/pheno4d_lstm.pt)
#  About 1 hour on a laptop CPU (step 4: RL ~10 min, greedy ~30 min, perimeter + random ~10 min).
#  Without the Pheno4D plants, step 3 uses generated demo plants and step 4 is skipped.
#
#  Other modes:
#     bash run.sh quick    steps 1-3 only (~7 min)
#     bash run.sh eval     steps 1 and 4 only (~50 min)
#     bash run.sh tables   steps 1 and 2 only (~1 min)
#     bash run.sh full     every Part B experiment from scratch, training included (about 4 days on one CPU)
#  Interrupted? Run the same command again: finished evaluations of step 4 are kept and skipped.
# ==========================================================================================
set -e
cd "$(dirname "$0")"
ROOT=$(pwd)
MODE=${1:-all}
EPISODES=${EVAL_EPISODES:-30}                      # scenes in step 4 (the report used 30)
unset PYTHONPATH                                   # e.g. ROS 2 adds its own Python packages
case "$MODE" in all|quick|eval|tables|full) ;; *) echo "unknown mode '$MODE' (all, quick, eval, tables, full)"; exit 1;; esac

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

[ "$MODE" = full ] && exec bash run_partb.sh

HAVE_P4D=0; ls data/pheno4d/*.npz >/dev/null 2>&1 && HAVE_P4D=1
HAVE_MODEL=0; [ -f ../models/pheno4d_lstm.pt ] && HAVE_MODEL=1

# ---------------------------------------------------------------- 2. report tables from saved results
if [ "$MODE" = all ] || [ "$MODE" = quick ] || [ "$MODE" = tables ]; then
  echo "== [2] rebuilding all report tables and figures from results/"
  bash tools/rebuild_tables.sh > /dev/null
  echo "   -> results_rebuilt/ ($(ls ../results_rebuilt | wc -l) files)"
fi
[ "$MODE" = tables ] && exit 0

# ---------------------------------------------------------------- 3. smoke test of the pipeline
if [ "$MODE" = all ] || [ "$MODE" = quick ]; then
  if [ $HAVE_P4D = 1 ]; then
    CFG=config_pheno4d.yaml; PLANTS="real Pheno4D test plants"
  else
    CFG=config_demo.yaml; PLANTS="procedural DEMO plants (download Pheno4D for real results, see DATA.md)"
    if ! ls data/demo_plants/*.npz >/dev/null 2>&1; then
      echo "   generating demo plants (about 2 min)"
      python tools/make_demo_plants.py --out data/demo_plants
    fi
  fi
  echo "== [3] smoke test on $PLANTS (3 scenes x 100 views)"
  Q=results_quick; mkdir -p $Q
  python train.py --config $CFG --out runs/quick --episodes 10 --max-steps 100 --start-episodes 2 | tail -3
  python evaluate.py --config $CFG --policy rl --model runs/quick/model_10.pt --episodes 3 --max-steps 100 --out $Q/rl | tail -1
  TRAINED=""
  if [ $HAVE_MODEL = 1 ]; then
    python evaluate.py --config $CFG --policy rl --model ../models/pheno4d_lstm.pt --episodes 3 --max-steps 100 --out $Q/trained | tail -1
    TRAINED="Trained agent (700 episodes)=$Q/trained.npz"
  else
    echo "   (models/ not present: download it from https://github.com/moshiurakash/rl_nbv_farmbot/tree/main/models)"
  fi
  python evaluate.py --config $CFG --policy greedy --episodes 3 --max-steps 100 --out $Q/greedy | tail -1
  python evaluate.py --config $CFG --policy random --episodes 3 --max-steps 100 --out $Q/random | tail -1
  REF="Toy agent (10 episodes)"; [ -n "$TRAINED" ] && REF="Trained agent (700 episodes)"
  python tools/compare.py --out $Q/quick --title "Smoke test: 3 scenes x 100 views on $PLANTS" --ref "$REF" \
    --eval ${TRAINED:+"$TRAINED"} "Toy agent (10 episodes)=$Q/rl.npz" "Greedy NBV=$Q/greedy.npz" "Random=$Q/random.npz" \
    --logs "toy agent=runs/quick/log.csv" > /dev/null
  echo; cat $Q/quick_table.md; echo
  echo "   (only checks that the pipeline runs; the results are the 30-scene evaluations below / in results/)"
fi

# ---------------------------------------------------------------- 4. re-run the main experiment (30 scenes)
if [ "$MODE" = all ] || [ "$MODE" = eval ]; then
  if [ $HAVE_P4D = 0 ] || [ $HAVE_MODEL = 0 ]; then
    echo "== [4] skipped: re-running the 30-scene evaluation needs nbv_rl/data/pheno4d/ (see DATA.md)"
    echo "       and models/pheno4d_lstm.pt. The saved results of every evaluation are in results/."
  else
    E=../results_reproduced; mkdir -p $E
    echo "== [4] re-running the main experiment: $EPISODES test scenes x 400 views on held-out Pheno4D plants (~50 min)"
    run_eval() {   # run_eval NAME [evaluate.py args]; skips a finished evaluation
      local name=$1; shift
      if [ -f $E/$name.npz ]; then echo "   [done] $name"; return 0; fi
      echo "   $name ..."
      python evaluate.py --config config_pheno4d.yaml --episodes $EPISODES --out $E/$name "$@" | tail -1
    }
    run_eval rl        --policy rl --model ../models/pheno4d_lstm.pt
    run_eval random    --policy random
    run_eval perimeter --policy perimeter
    run_eval greedy    --policy greedy
    python tools/compare.py --out $E/main --title "Re-run of the main experiment: Pheno4D test plants, $EPISODES scenes" \
      --ref "RL (LSTM)" --eval "RL (LSTM)=$E/rl.npz" "Greedy NBV=$E/greedy.npz" "Perimeter=$E/perimeter.npz" "Random=$E/random.npz" > /dev/null
    echo; cat $E/main_table.md
    python - "$E" "$EPISODES" <<'EOF'
import sys
import numpy as np
E, n = sys.argv[1], int(sys.argv[2])
print(f"Re-run vs. report (leaf / stem coverage after 400 views, mean of the same {n} scenes):")
print(f"  {'method':<12} {'re-run':>15} {'report':>15}")
for name, label in [("rl", "RL (LSTM)"), ("greedy", "Greedy"), ("perimeter", "Perimeter"), ("random", "Random")]:
    new = np.load(f"{E}/{name}.npz")
    old = np.load(f"../results/pheno4d_main/{'lstm' if name == 'rl' else name}.npz")
    k = min(n, len(old["roi"]))
    print(f"  {label:<12} {new['roi'][:, -1].mean():6.3f} / {new['occ'][:, -1].mean():.3f}"
          f"   {old['roi'][:k, -1].mean():6.3f} / {old['occ'][:k, -1].mean():.3f}")
print("Small differences (third decimal) can come from other library versions; the scenes are identical.")
EOF
  fi
fi
echo
echo "Done.  Report tables: results_rebuilt/   Smoke test: nbv_rl/results_quick/   Re-run: results_reproduced/"
