#!/usr/bin/env bash
# Phone notification via ntfy.  Usage: notify.sh "message"        (normal priority, with sound)
#                                       notify.sh --low "message"  (low priority: silent, journal only)
topic=$(cat "$HOME/.local/state/exp2x2/ntfy_topic") || exit 1
if [ "${1:-}" = --low ]; then
  shift
  curl -s -m 20 -H "Title: SSv2 2x2 : journal" -H "Priority: low" -H "Tags: memo" -d "$1" "https://ntfy.sh/$topic" > /dev/null
else
  curl -s -m 20 -H "Title: SSv2 2x2" -d "$1" "https://ntfy.sh/$topic" > /dev/null
fi
echo "$(date '+%F %T') NOTIFY $*" >> "$HOME/.local/state/exp2x2/orchestrate.log"
