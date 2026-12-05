#!/bin/zsh
# Added after the validation results: replay + L_cons (fixed in advance as the final model) was worse on val-200 than
# replay alone, so replay alone (the best system on validation) is also run once on the same 200 test lesions.
cd "$(dirname $0)/.."
while ! grep -q "slot 2b done" logs/final_slot2b.log; do sleep 60; done
echo "=== $(date) test qwen25vl3b_cset_r"
.venv/bin/python run_eval.py --split test --limit 200 --tag qwen25vl3b_cset_r --adapter adapters/qwen25vl3b_cset_r > logs/test_rep.log 2>&1 \
  || echo "test qwen25vl3b_cset_r FAILED"
echo "=== $(date) test slot 3 done"
