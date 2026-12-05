#!/bin/zsh
# Faster version of final_queue.sh (the hold margins are no longer needed, since Fig. 2c uses report-shaped Hold and
# pathology Update): two queues run at once, the project's limit. Usage: scripts/final_queue2.sh <pid to wait for|0>
# <tag>... ; each tag is run once on the test split, resuming a run the resource guard stopped.
cd "$(dirname $0)/.."
LIMIT=12300
wait_swap() { while [ $(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}') -gt $LIMIT ]; do sleep 30; done; }
run_test() {
  for try in 1 2 3; do
    wait_swap
    echo "=== $(date) test $1 (try $try)"
    .venv/bin/python run_eval.py --split test --limit 200 --tag $1 --adapter adapters/$1 >> logs/test_$1.log 2>&1 && return 0
  done
  echo "test $1 FAILED"
}
[ "$1" != 0 ] && while kill -0 $1 2>/dev/null; do sleep 20; done
shift
for tag in "$@"; do run_test $tag; done
echo "=== $(date) queue $@ done"
