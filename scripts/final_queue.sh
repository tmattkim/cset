#!/bin/zsh
# Remaining runs, one model process at a time (replaces test_runs2-4.sh and the end of final_runs3.sh after the
# resource guard stopped the final model's test run at swap > 12.8 GB). Before each run this waits until swap is well
# below the guard's limit, and a run the guard stops anyway is retried (run_eval.py resumes from its output file).
cd "$(dirname $0)/.."
LIMIT=12300
wait_swap() { while [ $(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}') -gt $LIMIT ]; do sleep 30; done; }
run_test() {  # result tag (adapter adapters/<tag>)
  for try in 1 2 3; do
    wait_swap
    echo "=== $(date) test $1 (try $try)"
    .venv/bin/python run_eval.py --split test --limit 200 --tag $1 --adapter adapters/$1 >> logs/test_$1.log 2>&1 && return 0
  done
  echo "test $1 FAILED"
}
run_test qwen25vl3b_cset_r_l1        # fixed in advance as the final model
run_test qwen25vl3b_sft              # warm-up
run_test qwen25vl3b_cset_r_noimg_l1  # best Selectivity on val-200
run_test qwen25vl3b_cset_r           # replay alone, level with it on val-200
wait_swap
echo "=== $(date) margins"
.venv/bin/python score_margins.py --models qwen25vl3b_sft qwen25vl3b_dpo_cset_v2 qwen25vl3b_cset_r qwen25vl3b_cset_r_noimg \
  qwen25vl3b_cset_r_l1 qwen25vl3b_cset_r_noimg_l1 >> logs/margins.log 2>&1 || echo "margins FAILED"
echo "=== $(date) queue done"
