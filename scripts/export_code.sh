#!/bin/zsh
# Copy the code (no data, weights, adapters or logs) into ../code, a folder ready to become the GitHub repo.
# Model outputs (results/*/val_none.jsonl) and their metrics are kept so every reported number can be re-derived.
# The report's sources and figures are copied from ../final into paper/, without the author's contact details.
cd "$(dirname $0)/.."
setopt nullglob
DEST=../code
mkdir -p $DEST/scripts $DEST/results
cp README.md requirements.txt fetch_metadata.py prepare_data.py run_eval.py metrics.py build_pairs.py train_sft.py \
   train_cset.py make_report_assets.py make_final_assets.py make_figures.py make_final_figures.py publication_style.py score_margins.py $DEST/ 2>/dev/null
cp scripts/final_runs.sh scripts/final_runs2.sh scripts/final_runs3.sh scripts/test_runs.sh scripts/test_runs2.sh scripts/test_runs3.sh scripts/test_runs4.sh scripts/final_queue.sh scripts/final_queue2.sh \
   scripts/eval_queue_report.sh scripts/guard.sh scripts/export_code.sh $DEST/scripts/
cp gitignore.template $DEST/.gitignore
for d in results/*/; do
  t=$(basename $d)
  case $t in smoke*) continue;; esac
  mkdir -p $DEST/results/$t
  cp $d/val_*.jsonl $d/test_*.jsonl $d/*.metrics*.json $DEST/results/$t/ 2>/dev/null
  rm -f $DEST/results/$t/*_t1.jsonl
done
for d in adapters/*/; do  # training logs and pair statistics (not the weights)
  t=$(basename $d)
  case $t in smoke*|_failed) continue;; esac
  mkdir -p $DEST/training_logs/$t
  cp $d/log.json $d/pairs_stats.json $DEST/training_logs/$t/ 2>/dev/null
done
mkdir -p $DEST/training_logs/qwen25vl3b_cset_r_noimg_l1_first_attempt_nan  # the diverged first attempt of run E
sed "s|$PWD/||g" logs/qwen25vl3b_cset_r_noimg_l1_train_nan.log > $DEST/training_logs/qwen25vl3b_cset_r_noimg_l1_first_attempt_nan/train.log
# the warm-up's turn-1 answers on 400 training lesions: every preference run builds its pairs from them, and
# make_final_assets.py rebuilds the pairs for the pair-composition numbers
cp results/qwen25vl3b_sft/train_none_t1.jsonl $DEST/results/qwen25vl3b_sft/
cp LICENSE THIRD_PARTY_NOTICES.md requirements.lock.txt $DEST/
mkdir -p $DEST/tests
cp tests/*.py $DEST/tests/

# the report: sources, generated numbers/tables/figures and example images from ../final
F=../final
rm -rf $DEST/paper
mkdir -p $DEST/paper/img
cp $F/results.tex $F/numbers.tex $F/results_table.tex $F/examples_table.tex $F/settings_table.tex $F/references.bib \
   $F/neurips_2026.sty $F/fig_design.pdf $F/fig_main.pdf $F/fig_appendix.pdf $DEST/paper/
cp $F/img/* $DEST/paper/img/
# no contact details in the public copy: the SUNet ID line becomes the affiliation and the e-mail line is dropped
sed -E -e 's/^([[:space:]]*)SUNet ID:.*$/\1Stanford University \\\\/' \
       -e '/[[:alnum:]._%+-]+@[[:alnum:].-]+\.[[:alpha:]]{2,}/d' $F/main.tex > $DEST/paper/main.tex
# main.pdf is compiled from the copy above (../final/main.pdf contains the contact details), offline (-C)
if command -v tectonic >/dev/null && (cd $DEST/paper && tectonic -C main.tex >/dev/null 2>&1); then
  echo "compiled paper/main.pdf"
else
  rm -f $DEST/paper/main.pdf
  echo "WARNING: tectonic failed or is missing; paper/main.pdf not included (cd $DEST/paper && tectonic main.tex)"
fi
echo "exported to $(cd $DEST && pwd): $(find $DEST -type f | wc -l) files, $(du -sh $DEST | cut -f1)"
