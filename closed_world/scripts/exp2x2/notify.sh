#!/usr/bin/env bash
# Sends a phone notification (ntfy.sh topic stored in ~/.local/state/exp2x2/ntfy_topic).
# Usage: notify.sh "message"
topic=$(cat "$HOME/.local/state/exp2x2/ntfy_topic") || exit 1
curl -s -m 20 -H "Title: SSv2 2x2" -d "$1" "https://ntfy.sh/$topic" > /dev/null
echo "$(date '+%F %T') NOTIFY $1" >> "$HOME/.local/state/exp2x2/orchestrate.log"
