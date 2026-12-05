#!/usr/bin/env bash
# Watchdog and scheduler for the 2x2 experiment (attention type x pooling head).
# Runs on gaia every 10 minutes (systemd user timer exp2x2.timer). It costs no tokens:
# Claude is only called (claude_agent.sh) when something needs a decision.
#
# Rules
#   - jobs.tsv lists the jobs in queue order, with a preferred host. A fine-tune
#     (pass >= 1) starts once the pre-training is done, on its preferred host if free,
#     otherwise on the first free machine of hosts.txt (6 primaries, then spares).
#     One job per machine, never more than MAX_PARALLEL (6) jobs at once.
#     "Free" = data + venv installed, no job of ours, GPU idle (util <= 20 %, mem < 2 GB).
#   - A job waits for a machine while fewer than 6 run, for 40 min: Claude agent
#     (incident) to find, provision and add more free 3090s to hosts.txt.
#   - Allowed hours (lab rule): weekdays 18:00-08:00 Paris time, weekends all day. From 07:45 every running job
#     is stopped (tmux killed) and marked "suspended"; at 18:00 it resumes on the same host
#     with training.resume=true. New jobs are not started after 07:00.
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
MAX_RESTARTS=12
STALE_S=2700
DOWN_S=2400
MAX_PARALLEL=7  # 6 for the 2x2 + 1 extra run (C on v3, requested 2026-12-05)
HHMM=$((10#$(TZ=Europe/Paris date +%H%M)))
DOW=$(TZ=Europe/Paris date +%u)   # 1=Monday ... 6=Saturday 7=Sunday (weekends: allowed all day)
STOP_TIME=0; (( DOW <= 5 && HHMM >= 735 && HHMM < 1800 )) && STOP_TIME=1
NEW_OK=0; (( DOW >= 6 || HHMM >= 1800 || HHMM < 700 )) && NEW_OK=1
POOL=$(grep -vE '^\s*(#|$)' "$DIR/hosts.txt")
GATEWAYS="$POOL"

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
  run_agent incident "$1: $2"
}
# Low-priority log of every start / stop / resume / end (no sound, no vibration on the phone):
# events of one pass of this script are batched into a single ntfy message at the end.
EVENTS=()
ev() { EVENTS+=("$1"); }
notify_low() {
  local topic; topic=$(cat "$ST/ntfy_topic" 2>/dev/null) || return 0
  curl -s -m 20 -H "Title: SSv2 2x2 : journal" -H "Priority: low" -H "Tags: memo" -d "$1" "https://ntfy.sh/$topic" > /dev/null || true
}
# Start a Claude agent in its own transient systemd unit: a plain background process would be
# killed by systemd together with this oneshot service as soon as this script exits.
run_agent() { # mode context
  systemd-run --user --collect --quiet --unit="exp2x2-agent-$1-$(date +%s)" \
    bash -c "'$DIR/claude_agent.sh' '$1' \"\$0\" >> '$ST/agent.log' 2>&1" "$2" \
    || log "could not start agent $1"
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
for n in "${names[@]}"; do echo "$n|$(status "$n")|$(cat "$ST/host_$n" 2>/dev/null || echo "${HOST[$n]}")|${LAST[$n]:-}"; done > "$ST/summary.txt"

hostof() { cat "$ST/host_$1" 2>/dev/null || echo "${HOST[$1]}"; }
host_free() { # host -> 0 if usable for a new job
  local h=$1 m
  for m in "${names[@]}"; do
    [ "$(status "$m")" = running ] && [ "$(hostof "$m")" = "$h" ] && return 1
  done
  # a host still being provisioned (provision.log without provision.done=OK) is not usable yet
  rssh "$h" "{ test ! -e /Data/$U/provision.log || grep -qx OK /Data/$U/provision.done 2>/dev/null; } && test -x /Data/$U/venv/bin/python && grep -q 'version_info = 3.12' /Data/$U/venv/pyvenv.cfg && test -d /Data/$U/data/train && nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' '{exit (\$1<=20 && \$2<2000)?0:1}'" 2>/dev/null
}
launch() { # name host -> 0 launched
  local n=$1 h=$2 r extra=""
  r=$(cat "$ST/restarts_$n" 2>/dev/null || echo 0)
  (( r > 0 )) || [ -f "$ST/resume_$n" ] && extra=" training.resume=true"
  rssh "$h" "tmux kill-session -t $n 2>/dev/null; tmux new -d -s $n 'bash $LAB_REPO/closed_world/scripts/exp2x2/run_job.sh $n ${ARGS[$n]}$extra'" \
    && { echo "$h" > "$ST/host_$n"; rm -f "$ST/resume_$n"; setstatus "$n" running; date +%s > "$ST/started_$n"; log "launched $n on $h (restarts=$r)"
         if [ -n "$extra" ]; then ev "🔄 $n reprend sur $h (depuis son checkpoint)"; else ev "🚀 $n démarre sur $h"; fi; return 0; }
  return 1
}

pretrain_done=0; [ "$(status pretrain_v1)" = done ] && pretrain_done=1

# --- outside allowed hours: stop everything, resume at 18:00 ------------------------------
if (( STOP_TIME )); then
  for n in "${names[@]}"; do
    [ "$(status "$n")" = running ] || continue
    h=$(hostof "$n")
    [ "${EXIT[$n]:--}" = 0 ] && { setstatus "$n" done; ev "✅ $n terminé (${LAST[$n]:-})"; continue; }
    if rssh "$h" "p=\$(tmux list-panes -t $n -F '#{pane_pid}' 2>/dev/null); if [ -n \"\$p\" ]; then pkill -TERM -s \$p; sleep 5; pkill -KILL -s \$p; fi; tmux kill-session -t $n 2>/dev/null; true"; then
      touch "$ST/resume_$n"; setstatus "$n" suspended; log "$n stopped on $h (outside 18:00-08:00)"
      ev "⏸️ $n arrêté sur $h (plage horaire), reprise à 18h"
    else
      log "$n : could not reach $h to stop it"
    fi
  done
fi

nrun=0; for n in "${names[@]}"; do [ "$(status "$n")" = running ] && nrun=$((nrun+1)); done
tried=""; waiting=0
for n in "${names[@]}"; do
  st=$(status "$n"); h=$(hostof "$n")
  case $st in
    suspended)
      (( STOP_TIME )) && continue
      (( nrun >= MAX_PARALLEL )) && continue
      # Own host first; otherwise any free host (fine-tunes: resume state copied from the old host).
      cands="$h $POOL"
      placed=0
      for c in $cands; do
        [[ " $tried " == *" $c "* ]] && continue
        tried="$tried $c "
        if host_free "$c"; then
          if [ "$c" != "$h" ] && [[ "${ARGS[$n]}" == *resume_dir* ]]; then
            # Move the local resume state from the old host (1 GbE lab-to-lab copy, ~1.5 GB).
            rf=$(sed -E 's/.*checkpoint_path=[^ ]*\/([^ /]+)\.pt.*/\1_resume.pt/' <<< "${ARGS[$n]}")
            if rssh "$c" "mkdir -p /Data/$U/resume && rsync -a -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new' $U@$h.polytechnique.fr:/Data/$U/resume/$rf /Data/$U/resume/"; then
              log "$n : resume state $rf copied $h -> $c"
            else
              log "$n : could not copy $rf from $h to $c"; continue
            fi
          fi
          launch "$n" "$c" && { placed=1; nrun=$((nrun+1)); }; break
        fi
      done
      (( placed )) || { waiting=1; log "$n : waiting for a free host to resume"; }
      ;;
    pending)
      (( NEW_OK )) || continue
      (( ${PASS[$n]} >= 1 && pretrain_done == 0 )) && continue
      (( nrun >= MAX_PARALLEL )) && continue
      placed=0
      for c in ${HOST[$n]} $POOL; do
        [[ " $tried " == *" $c "* ]] && continue
        tried="$tried $c "
        if host_free "$c"; then launch "$n" "$c" && { placed=1; nrun=$((nrun+1)); }; break; fi
      done
      (( placed )) || waiting=1
      ;;
    running)
      e=${EXIT[$n]:--}
      if [ "$e" = 0 ]; then
        setstatus "$n" done; rm -f "$ST/down_since_$n"; ev "✅ $n terminé sur $h (${LAST[$n]:-})"
        continue
      elif [ "$e" != - ]; then
        setstatus "$n" failed; ev "❌ $n a planté sur $h (code $e)"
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
            log "$n died on $h without exit code, relaunching with resume (#$r)"; ev "⚠️ $n s'est arrêté sans prévenir sur $h (relance n°$r)"; launch "$n" "$h"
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

# --- not enough free machines -----------------------------------------------------------
if (( waiting )); then
  first=$(cat "$ST/nohost_since" 2>/dev/null || { date +%s | tee "$ST/nohost_since"; })
  if (( $(date +%s) - first > DOWN_S )); then
    escalate "nohost_$(( $(date +%s) / 14400 ))" "seulement $nrun runs en cours sur $MAX_PARALLEL : aucune machine libre dans hosts.txt depuis 40 min. Chercher d'autres RTX 3090 libres (noms de poissons), y installer venv + données, les ajouter à hosts.txt"
  fi
else
  rm -f "$ST/nohost_since"
fi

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
  run_agent final "tous les runs sont terminés"
fi
(( ${#EVENTS[@]} )) && notify_low "$(printf '%s\n' "${EVENTS[@]}")"
exit 0
