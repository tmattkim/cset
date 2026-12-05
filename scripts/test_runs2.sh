#!/bin/zsh
# After slot 1 (the final model's val-200 and test runs): the warm-up on the same 200 test lesions, run once.
cd "$(dirname $0)/.."
while ! grep -q "slot 1 done" logs/final_slot1b.log; do sleep 60; done
echo "=== $(date) test qwen25vl3b_sft"
.venv/bin/python run_eval.py --split test --limit 200 --tag qwen25vl3b_sft --adapter adapters/qwen25vl3b_sft > logs/test_sft.log 2>&1 \
  || echo "test qwen25vl3b_sft FAILED"
echo "=== $(date) test slot 2 done"
