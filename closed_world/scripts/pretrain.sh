#!/usr/bin/env bash
# Run `pretrain.py` for one Hydra experiment inside a detached tmux session,
# so the job survives SSH disconnects. Output is appended to
# closed_world/logs/<experiment>_pretrain.log.
#
# Usage:
#   ./pretrain.sh <experiment_name>            # fresh start
#   ./pretrain.sh <experiment_name> --resume   # continue from the *_resume.pt checkpoint
#
# Set CONDA_ENV to activate a conda environment first (optional).
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: $0 <experiment_name> [--resume]"
    exit 1
fi

EXPERIMENT="$1"
RESUME_ARG=""
[ "${2:-}" = "--resume" ] && RESUME_ARG=" training.resume=true"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${ROOT}/src"
LOG_FILE="${ROOT}/logs/${EXPERIMENT}_pretrain.log"
SESSION="pretrain_${EXPERIMENT}"
mkdir -p "${ROOT}/logs"

ACTIVATE=""
[ -n "${CONDA_ENV:-}" ] && ACTIVATE="conda activate ${CONDA_ENV} && "

tmux new-session -d -s "$SESSION" -c "$SRC_DIR"
tmux pipe-pane -t "$SESSION" -o "cat >> ${LOG_FILE}"
tmux send-keys -t "$SESSION" "${ACTIVATE}python pretrain.py experiment=${EXPERIMENT}${RESUME_ARG}; tmux kill-session -t ${SESSION}" Enter

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Started on $(hostname) (resume=${RESUME_ARG:+true})" >> "${LOG_FILE}"
echo "Session '${SESSION}' started. Logs: ${LOG_FILE}"
echo "Attach with: tmux attach -t ${SESSION}"
