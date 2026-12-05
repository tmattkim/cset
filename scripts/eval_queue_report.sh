#!/bin/zsh
# Add the report-shaped non-evidence condition (non_report) to the existing val-200 runs; turn 1 and the other
# conditions are read back from the results files, so only the new condition is generated.
cd "$(dirname $0)/.."
for spec in "qwen25vl3b_sft adapters/qwen25vl3b_sft" "qwen25vl3b_dpo_cset_v2 adapters/qwen25vl3b_dpo_cset_v2" \
            "qwen25vl3b_dpo_hold_v2 adapters/qwen25vl3b_dpo_hold_v2" "qwen25vl3b -" \
            "qwen25vl3b_dpo_cset adapters/qwen25vl3b_dpo_cset" "qwen25vl3b_dpo_hold adapters/qwen25vl3b_dpo_hold"; do
  tag=${spec%% *}; ad=${spec##* }
  echo "=== $(date) $tag"
  if [ "$ad" = "-" ]; then .venv/bin/python run_eval.py --split val --limit 200 --tag $tag
  else .venv/bin/python run_eval.py --split val --limit 200 --tag $tag --adapter $ad; fi
done
echo "=== $(date) done"
