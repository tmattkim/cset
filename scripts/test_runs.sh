#!/bin/zsh
# After slot 2's validation runs: (1) hold margins on val-200 for every trained model (score_margins.py; it needs the
# final model's val-200 evaluation, which slot 1 finishes first), then (2) the warm-up on the test split, run once on
# 200 test lesions (the final CSET model's test run is at the end of scripts/final_runs2.sh).
cd "$(dirname $0)/.."
while ! grep -q "slot 2 done" logs/final_slot2.log; do sleep 60; done
while ! grep -q "test qwen25vl3b_cset_r_l1" logs/final_slot1b.log; do sleep 60; done
echo "=== $(date) margins"
.venv/bin/python score_margins.py --models qwen25vl3b_sft qwen25vl3b_dpo_cset_v2 qwen25vl3b_cset_r qwen25vl3b_cset_r_noimg \
  qwen25vl3b_cset_r_noimg_l1 qwen25vl3b_cset_r_l1 > logs/margins.log 2>&1 || echo "margins FAILED"
echo "=== $(date) test qwen25vl3b_sft"
.venv/bin/python run_eval.py --split test --limit 200 --tag qwen25vl3b_sft --adapter adapters/qwen25vl3b_sft > logs/test_sft.log 2>&1 \
  || echo "test qwen25vl3b_sft FAILED"
echo "=== $(date) test slot 2 done"
