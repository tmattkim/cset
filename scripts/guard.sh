#!/bin/zsh
# Resource guard: kill only this project's Python model processes if free disk < 1.5 GB or swap > 12.5 GB.
while true; do
  free_kb=$(df -k / | awk 'NR==2 {print $4}')
  swap_mb=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
  if [ "$free_kb" -lt 1572864 ] || [ "$swap_mb" -gt 12800 ]; then
    echo "$(date) free=${free_kb}KB swap=${swap_mb}MB -> killing model processes" >> logs/disk_guard.log
    pkill -f "Python run_eval.py"; pkill -f "Python train_cset.py"; pkill -f "python run_eval.py"; pkill -f "python train_cset.py"
  fi
  sleep 20
done
