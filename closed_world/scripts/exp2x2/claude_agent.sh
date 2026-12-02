#!/usr/bin/env bash
# Starts a fresh, headless Claude Code session for the 2x2 experiment.
# Usage: claude_agent.sh incident|check|final "context"
#   incident: called by orchestrate.sh when something needs a decision
#   check:    periodic review, every 4 h (systemd timer exp2x2-check.timer)
#   final:    all runs done: TTA evaluation, benchmark, analysis, report
# A fresh session reads ETAT.md instead of a long conversation, so each call stays cheap.
set -u
MODE=$1; CTX=${2:-}
DIR=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$DIR/../../.." && pwd)
ST=$HOME/.local/state/exp2x2
exec 8>"$ST/agent.lock"; flock -w 5400 8 || { echo "agent lock busy, giving up: $MODE $CTX"; exit 1; }
[ "$MODE" = check ] && [ -f "$ST/milestone_2" ] && [ -f "$ST/final_done" ] && exit 0
case $MODE in
  check) MODEL=sonnet ;;
  *)     MODEL=opus ;;
esac
PROMPT="Tu es l'agent autonome de l'expérience 2x2 (attention x tête) du dépôt what-happens-next.
Mode : $MODE. Contexte : $CTX
Lis d'abord ETAT.md à la racine du dépôt : il décrit le plan, l'infrastructure, tes outils et tes règles, et ce que chaque mode attend de toi.
Tu travailles sans le développeur : agis, puis consigne ce que tu as fait dans le journal de ETAT.md."
cd "$REPO"
echo "=== $(date '+%F %T') start $MODE ($MODEL): $CTX"
"$HOME/.local/bin/claude" -p "$PROMPT" --model "$MODEL" \
  --allowedTools "Bash" "Read" "Edit" "Write" "Glob" "Grep" "mcp__claude-artifacts" \
  --max-turns 80 2>&1 | tail -40
echo "=== $(date '+%F %T') end $MODE"
