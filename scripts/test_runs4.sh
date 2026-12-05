#!/bin/zsh
# Added after the validation results: the two best systems on val-200 (replay alone, and replay + L_cons without
# image-assertion hold pairs; Selectivity CIs overlap) are both run once on the same 200 test lesions, next to the
# warm-up and the model fixed in advance (replay + L_cons with image pairs). This script runs the second of them.
cd "$(dirname $0)/.."
while ! grep -q "test slot 2 done" logs/test_slot2b.log; do sleep 60; done
echo "=== $(date) test qwen25vl3b_cset_r_noimg_l1"
.venv/bin/python run_eval.py --split test --limit 200 --tag qwen25vl3b_cset_r_noimg_l1 --adapter adapters/qwen25vl3b_cset_r_noimg_l1 \
  > logs/test_noimgl.log 2>&1 || echo "test qwen25vl3b_cset_r_noimg_l1 FAILED"
echo "=== $(date) test slot 4 done"
