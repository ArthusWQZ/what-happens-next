#!/usr/bin/env bash
# Runs one training job on a lab machine, in the foreground (started inside tmux).
# Usage: run_job.sh NAME SCRIPT [hydra overrides...]
# Log: closed_world/logs/exp2x2/NAME.log (NFS). Exit code: NAME.exit, written when the process ends.
set -u
NAME=$1; SCRIPT=$2; shift 2
REPO=$HOME/Documents/Modal/what-happens-next
LOGDIR=$REPO/closed_world/logs/exp2x2
mkdir -p "$LOGDIR"
export SSV2_DATA_ROOT=/Data/arthus.wauquiez/data
cd "$REPO/closed_world/src"
rm -f "$LOGDIR/$NAME.exit"
echo "=== start $(date -Is) on $(hostname -s): $SCRIPT $*" >> "$LOGDIR/$NAME.log"
/Data/arthus.wauquiez/venv/bin/python -u "$SCRIPT" "$@" >> "$LOGDIR/$NAME.log" 2>&1
echo $? > "$LOGDIR/$NAME.exit"
