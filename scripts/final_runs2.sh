#!/bin/zsh
# Revised slot 1 (replaces runs B and C of final_runs.sh): after run A's evaluation, train the full CSET objective on
# the full pair set (pilot 2 + turn-1 replay + L_cons, lambda 1), evaluate it on val-200, then run it once on the
# test split. This model was fixed as the final model before any test result was seen.
# Usage: scripts/final_runs2.sh <pid of run A's evaluation>
cd "$(dirname $0)/.."
while kill -0 $1 2>/dev/null; do sleep 30; done
echo "=== $(date) eval qwen25vl3b_cset_r finished"
COMMON=(--mode cset --reply native --hold_class_cap 20 --loss_type dpop --delta 5 --epochs 0.5 --replay 1)
name=qwen25vl3b_cset_r_l1
echo "=== $(date) train $name --lam 1"
.venv/bin/python train_cset.py $COMMON --name $name --lam 1 > logs/${name}_train.log 2>&1 || echo "train $name FAILED"
echo "=== $(date) eval $name"
.venv/bin/python run_eval.py --split val --limit 200 --tag $name --adapter adapters/$name > logs/${name}_eval.log 2>&1 \
  || echo "eval $name FAILED"
echo "=== $(date) test $name"
.venv/bin/python run_eval.py --split test --limit 200 --tag $name --adapter adapters/$name > logs/test_final.log 2>&1 \
  || echo "test $name FAILED"
echo "=== $(date) slot 1 done"
