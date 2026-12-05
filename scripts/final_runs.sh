#!/bin/zsh
# Final-report runs. Usage: scripts/final_runs.sh <slot>. Each slot trains then evaluates (val-200) its runs in order;
# two slots run at once (at most two model processes). All runs start from pilot 2 (native pairs, class cap 20,
# DPO-Positive delta 5, half an epoch) and add turn-1 replay (weight 1).
cd "$(dirname $0)/.."
COMMON=(--mode cset --reply native --hold_class_cap 20 --loss_type dpop --delta 5 --epochs 0.5 --replay 1)
run() {  # name, extra flags...
  local name=$1; shift
  if [ ! -f adapters/$name/log.json ]; then
    echo "=== $(date) train $name $@"
    .venv/bin/python train_cset.py $COMMON --name $name "$@" > logs/${name}_train.log 2>&1 || { echo "train $name FAILED"; return 1; }
  fi
  echo "=== $(date) eval $name"
  .venv/bin/python run_eval.py --split val --limit 200 --tag $name --adapter adapters/$name > logs/${name}_eval.log 2>&1 \
    || echo "eval $name FAILED"
}
if [ "$1" = 1 ]; then
  run qwen25vl3b_cset_r                  # A: pilot 2 + turn-1 replay, lambda 0
  run qwen25vl3b_cset_r_rep --report_pairs                 # B: A + report-shaped hold pairs
  run qwen25vl3b_cset_r_rep_l1 --report_pairs --lam 1      # C: B + L_cons
else
  while ! grep -q "^=== .* done$" logs/eval_queue_report.log; do sleep 30; done
  run qwen25vl3b_cset_r_noimg --no_image_hold              # D: A without image-assertion hold pairs
  run qwen25vl3b_cset_r_noimg_l1 --no_image_hold --lam 1   # E: D + L_cons (channel transfer)
fi
echo "=== $(date) slot $1 done"
