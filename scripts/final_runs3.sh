#!/bin/zsh
# Replaces slot 2's run E and scripts/test_runs.sh. Run E (no image-assertion hold pairs, lambda 1) diverged to NaN at
# optimizer step 38 (log: logs/qwen25vl3b_cset_r_noimg_l1_train_nan.log), so it is retrained with the same settings plus
# --grad_guard 1, evaluated on val-200, and then the hold margins are scored for every trained model.
# The warm-up's test run follows the final model's test run in slot 1 (scripts/test_runs2.sh).
cd "$(dirname $0)/.."
COMMON=(--mode cset --reply native --hold_class_cap 20 --loss_type dpop --delta 5 --epochs 0.5 --replay 1)
name=qwen25vl3b_cset_r_noimg_l1
echo "=== $(date) train $name --no_image_hold --lam 1 --grad_guard 1"
.venv/bin/python train_cset.py $COMMON --name $name --no_image_hold --lam 1 --grad_guard 1 > logs/${name}_train.log 2>&1 \
  || echo "train $name FAILED"
echo "=== $(date) eval $name"
.venv/bin/python run_eval.py --split val --limit 200 --tag $name --adapter adapters/$name > logs/${name}_eval.log 2>&1 \
  || echo "eval $name FAILED"
echo "=== $(date) margins"
.venv/bin/python score_margins.py --models qwen25vl3b_sft qwen25vl3b_dpo_cset_v2 qwen25vl3b_cset_r qwen25vl3b_cset_r_noimg \
  qwen25vl3b_cset_r_l1 qwen25vl3b_cset_r_noimg_l1 > logs/margins.log 2>&1 || echo "margins FAILED"
echo "=== $(date) slot 2b done"
