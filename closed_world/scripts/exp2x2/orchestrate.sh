#!/usr/bin/env bash
# Watchdog and scheduler for the 2x2 experiment (attention type x pooling head).
# Runs on gaia every 10 minutes (systemd user timer exp2x2.timer). It costs no tokens:
# Claude is only called (claude_agent.sh) when something needs a decision.
#
# Rules
#   - jobs.tsv lists the jobs. A job starts when the pre-training is done (pass >= 1)
#     and every earlier job on the same host is done: one job per machine at most,
#     so never more than 6 machines in use.
#   - Process gone without an exit code (machine rebooted): relaunch with
#     training.resume=true, automatically, up to MAX_RESTARTS times.
#   - Non-zero exit, NaN loss, log silent for 45 min, host down for 40 min:
#     phone notification + Claude agent (incident).
#   - End of pre-training, of pass 1 and of all jobs: phone notification;
#     at the very end, Claude agent (final report).
#
# State: ~/.local/state/exp2x2/ (status_<job>, restarts_<job>, orchestrate.log, ...).
# Pause everything: touch ~/.local/state/exp2x2/paused
set -u
DIR=$(cd "$(dirname "$0")" && pwd)
JOBS=$DIR/jobs.tsv
ST=$HOME/.local/state/exp2x2
mkdir -p "$ST"
LOG=$ST/orchestrate.log
U=arthus.wauquiez
LAB_REPO='~/Documents/Modal/what-happens-next'
LOGDIR=Documents/Modal/what-happens-next/closed_world/logs/exp2x2
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=10 -o ServerAliveCountMax=2)
MAX_RESTARTS=6
STALE_S=2700
DOWN_S=2400
GATEWAYS="gardon anchois brochet carrelet mulet piranha truite lieu saumon sole"

exec 9>"$ST/lock"; flock -n 9 || exit 0
[ -f "$ST/paused" ] && exit 0

log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
notify() {
  local topic; topic=$(cat "$ST/ntfy_topic" 2>/dev/null) || return 0
  curl -s -m 20 -H "Title: SSv2 2x2" -d "$1" "https://ntfy.sh/$topic" > /dev/null || true
  log "NOTIFY $1"
}
escalate() { # key message
  [ -f "$ST/escalated_$1" ] && return
  date +%s > "$ST/escalated_$1"
  log "ESCALATE $1: $2"
  echo "$(date '+%F %T') $1: $2" >> "$ST/incidents.txt"
  notify "Problème : $2. Claude prend la main."
  nohup "$DIR/claude_agent.sh" incident "$1: $2" >> "$ST/agent.log" 2>&1 &
}
status() { cat "$ST/status_$1" 2>/dev/null || echo pending; }
setstatus() { echo "$2" > "$ST/status_$1"; log "$1 -> $2"; }
rssh() { "${SSH[@]}" "$U@$1.polytechnique.fr" "$2"; }

# --- job table -----------------------------------------------------------------------
names=(); declare -A PASS HOST ARGS
while IFS=$'\t' read -r n p h a; do
  [[ -z "$n" || "$n" == \#* ]] && continue
  names+=("$n"); PASS[$n]=$p; HOST[$n]=$h; ARGS[$n]=$a
done < "$JOBS"

# --- one SSH call to any reachable lab machine reads every log (they are on NFS) ------
GW=""
for g in $GATEWAYS; do rssh "$g" true 2>/dev/null && { GW=$g; break; }; done
if [ -z "$GW" ]; then
  first=$(cat "$ST/all_down_since" 2>/dev/null || { date +%s | tee "$ST/all_down_since"; })
  (( $(date +%s) - first > DOWN_S )) && escalate lab_down "aucune machine du labo ne répond depuis 40 min"
  exit 0
fi
rm -f "$ST/all_down_since"
declare -A EXIT AGE NAN LAST
while IFS='|' read -r n e a nan last; do
  EXIT[$n]=$e; AGE[$n]=$a; NAN[$n]=$nan; LAST[$n]=$last
done < <(rssh "$GW" "cd $LOGDIR 2>/dev/null || exit 0; now=\$(date +%s)
for n in ${names[*]}; do
  e=\$(cat \$n.exit 2>/dev/null || echo -)
  if [ -f \$n.log ]; then a=\$((now - \$(stat -c %Y \$n.log))); nan=\$(grep -ciE 'loss[ =]+nan' \$n.log)
    last=\$(grep -E '^Epoch|^SWA val|^Done' \$n.log | tail -1 | cut -c1-100)
  else a=-1; nan=0; last=; fi
  echo \"\$n|\$e|\$a|\$nan|\$last\"
done")
for n in "${names[@]}"; do echo "$n|$(status "$n")|${HOST[$n]}|${LAST[$n]:-}"; done > "$ST/summary.txt"

launch() { # name -> 0 launched, 1 skipped (GPU busy with another job)
  local n=$1 h=${HOST[$1]} r extra=""
  r=$(cat "$ST/restarts_$n" 2>/dev/null || echo 0)
  (( r > 0 )) && extra=" training.resume=true"
  if ! rssh "$h" "test -x /Data/$U/venv/bin/python && test -d /Data/$U/data/train"; then
    escalate "noenv_${n}_$h" "$n : données ou environnement absents sur $h"
    return 1
  fi
  if ! rssh "$h" "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk '{exit (\$1>20)?0:1}'"; then
    log "$n : GPU occupé par un autre job sur $h, lancement reporté"
    return 1
  fi
  rssh "$h" "tmux kill-session -t $n 2>/dev/null; tmux new -d -s $n 'bash $LAB_REPO/closed_world/scripts/exp2x2/run_job.sh $n ${ARGS[$n]}$extra'" \
    && { setstatus "$n" running; date +%s > "$ST/started_$n"; rm -f "$ST/blocked_since_$n"; log "launched $n on $h (restarts=$r)"; return 0; }
  return 1
}

pretrain_done=0; [ "$(status pretrain_v1)" = done ] && pretrain_done=1

for n in "${names[@]}"; do
  st=$(status "$n"); h=${HOST[$n]}
  case $st in
    pending)
      (( ${PASS[$n]} >= 1 && pretrain_done == 0 )) && continue
      ok=1
      for m in "${names[@]}"; do
        [ "$m" = "$n" ] && break
        [ "${HOST[$m]}" = "$h" ] && [ "$(status "$m")" != done ] && ok=0
      done
      if (( ok )); then
        if launch "$n"; then
          :
        else
          first=$(cat "$ST/blocked_since_$n" 2>/dev/null || { date +%s | tee "$ST/blocked_since_$n"; })
          (( $(date +%s) - first > DOWN_S )) && escalate "blocked_$n" "$n : GPU de $h occupé par un autre job depuis 40 min, lancement bloqué"
        fi
      fi
      ;;
    running)
      e=${EXIT[$n]:--}
      if [ "$e" = 0 ]; then
        setstatus "$n" done; rm -f "$ST/down_since_$n"
        continue
      elif [ "$e" != - ]; then
        setstatus "$n" failed
        escalate "fail_$n" "$n s'est arrêté avec le code $e sur $h"
        continue
      fi
      if (( ${NAN[$n]:-0} > 0 )); then
        escalate "nan_$n" "$n : perte NaN sur $h"
      fi
      if rssh "$h" "tmux has-session -t $n 2>/dev/null && echo alive || echo dead" > "$ST/probe" 2>/dev/null; then
        rm -f "$ST/down_since_$n"
        if grep -q dead "$ST/probe"; then
          # No exit code and no process: the machine rebooted under the job.
          r=$(( $(cat "$ST/restarts_$n" 2>/dev/null || echo 0) + 1 )); echo $r > "$ST/restarts_$n"
          if (( r > MAX_RESTARTS )); then
            setstatus "$n" failed; escalate "restarts_$n" "$n a dû être relancé plus de $MAX_RESTARTS fois sur $h"
          else
            log "$n died on $h without exit code, relaunching with resume (#$r)"; launch "$n"
          fi
        elif (( ${AGE[$n]:--1} > STALE_S )); then
          escalate "stale_${n}_$(cat "$ST/started_$n")" "$n : journal muet depuis $(( ${AGE[$n]} / 60 )) min sur $h"
        fi
      else
        first=$(cat "$ST/down_since_$n" 2>/dev/null || { date +%s | tee "$ST/down_since_$n"; })
        (( $(date +%s) - first > DOWN_S )) && escalate "down_${n}_$h" "$h (job $n) injoignable depuis 40 min"
      fi
      ;;
  esac
done

# --- milestones ------------------------------------------------------------------------
all_done() { for n in "${names[@]}"; do [ "${PASS[$n]}" -le "$1" ] && [ "$(status "$n")" != done ] && return 1; done; return 0; }
acc() { echo "${LAST[$1]}" | grep -oE '[0-9]\.[0-9]{4}' | tail -1; }
summary() { for n in "${names[@]}"; do [ "${PASS[$n]}" -eq "$1" ] && printf '%s %s, ' "$n" "$(acc "$n")"; done; }
if all_done 0 && [ ! -f "$ST/milestone_0" ]; then
  touch "$ST/milestone_0"; notify "Pré-entraînement v1 terminé. Les fine-tunes de la passe 1 démarrent."
fi
if all_done 1 && [ ! -f "$ST/milestone_1" ]; then
  touch "$ST/milestone_1"; notify "Passe 1 terminée. Val top-1 : $(summary 1)"
fi
if all_done 2 && [ ! -f "$ST/milestone_2" ]; then
  touch "$ST/milestone_2"; notify "Les 12 fine-tunes sont terminés. Claude prépare l'analyse et le rapport."
  nohup "$DIR/claude_agent.sh" final "tous les runs sont terminés" >> "$ST/agent.log" 2>&1 &
fi
exit 0
