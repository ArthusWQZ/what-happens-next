#!/bin/bash
# Final evaluation of the 2x2 experiment, run on a lab machine (final mode).
# Usage: final_eval.sh eval CELL...   single-view and 10-view TTA val accuracy for the 3 seeds of each cell
#        final_eval.sh bench          plain vs DST throughput/memory benchmark
#        final_eval.sh submit         Kaggle submissions for C_v3_s1 and the best v1 C run
set -u
cd ~/Documents/Modal/what-happens-next/closed_world/src
export SSV2_DATA_ROOT=/Data/arthus.wauquiez/data
PY=/Data/arthus.wauquiez/venv/bin/python
mode=$1; shift
case $mode in
  eval)
    for cell in "$@"; do
      ckpts=$(printf '../checkpoints/exp2x2_%s_s%d.pt ' "$cell" 1 "$cell" 2 "$cell" 3)
      $PY ensemble.py --no-tta --checkpoints $ckpts
      $PY ensemble.py --tta --checkpoints $ckpts
    done ;;
  bench)
    $PY bench_attention.py --out ../logs/exp2x2/bench_attention.csv ;;
  submit)
    mkdir -p ../submissions
    $PY create_submission.py experiment=exp2x2_C_v3 training.checkpoint_path=../checkpoints/exp2x2_C_v3_s1.pt \
      dataset.submission_output=../submissions/exp2x2_C_v3_s1_tta.csv
    $PY create_submission.py experiment=exp2x2_C training.checkpoint_path=../checkpoints/exp2x2_${1:-C_s3}.pt \
      dataset.submission_output=../submissions/exp2x2_${1:-C_s3}_tta.csv ;;
esac
echo "FINAL_EVAL_DONE $mode"
