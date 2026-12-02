#!/bin/bash
# lab-window.sh: one lab "window" for a locally served native Radiance config: stop the running server, optionally install a
# release bundle and run Gate E, optionally run one command on the freed cards, then start the config again and wait until it
# answers /health. Every transition is checked: the first failure stops the window (exit non-zero) and nothing later runs.
#
# Usage:
#   bash tools/lab/radiance/lab-window.sh --release-root DIR --config YAML --run-dir DIR --work-root DIR --model-root DIR \
#        --log-dir DIR [options]
#
# Required
#   --release-root DIR   installed release to START from (the directory holding radiance_home/bin/bc-serve)
#   --config YAML        the native config to serve (its first `model` key names the served config; see --name)
#   --run-dir DIR        the server's run directory
#   --work-root DIR      bc-serve's work root
#   --model-root DIR     model store root
#   --log-dir DIR        where this window writes its step record and per-step logs (created if missing)
# Options
#   --name NAME          served config name (default: the YAML file name without .yaml)
#   --stop-root DIR      release the RUNNING server was started from, used for `bc-serve stop` (default: --release-root)
#   --skip-stop          nothing is running: do not stop (otherwise a failing stop ends the window)
#   --install-bundle DIR --install-tag TAG --install-root DIR
#                        install the release bundle in DIR (one *.tar.gz and one *.receipt.json) as TAG into the install root
#                        with `bc-release install`; --release-root normally is INSTALL_ROOT/releases/TAG
#   --gate-e TAG         run tools/lab/radiance/gate-e.sh TAG --wait after the install; a failure ends the window
#   --gate-e-result FILE the result file for Gate E (appended)
#   --run CMD            a command run once after the stop/install, before the restart, under the window's step record
#                        (for example a card test taking its own lease); a non-zero exit ends the window; --run-timeout S
#                        bounds it (default 3300)
#   --port N             the server port (default: the first `port:` in the YAML)
#   --lease-resource R   the agent-lease resource held while the server runs (default gpu)
#   --lease-ttl T        lease TTL, one unit (default 12h)
#   --health-timeout S   seconds to wait for /health (default 1800)
#   --no-restart         stop after the stop/install/gate/run steps and leave the server down
# Environment: ROCM_PATH must name the ROCm SDK (HIP_PATH defaults to it); LD_LIBRARY_PATH and BC_WORK_ROOT are used as set;
# AGENT_INSTANCE is exported by the instance supervisor.
#
# Failed Gate E policy: a failed install or Gate E leaves production DOWN (the window stops; the candidate is never started
# automatically). Start the server by hand, or rerun with --skip-stop and without --gate-e, once you accept the state.
#
# Readiness is tied to THIS start. The run directory is new (the old one was renamed) and the lease holder PID is recorded in
# RUN_DIR/lease.pid. "restarted" needs all of: the holder alive; RUN_DIR/session.json (written only by the bc-serve that was
# started under that holder) holding a `running` event; an `engine` started-event PID that is alive and descends from the holder;
# and /health answering. A different process answering the port, or a lease that was denied, delayed past the timeout or
# stale, never satisfies it. On SIGINT/SIGTERM during startup the window stops the server it launched (`bc-serve stop`, then the
# holder if still alive) so no detached startup is left behind; after a health timeout the holder is left running on purpose
# (its PID is in lease.pid) for inspection.
#
# Gate E is always the real gate-e.sh unless the caller passes the test-only option --test-gate-e-script PATH (used by the card-free
# tests); a substituted Gate E prints "GATE E SUBSTITUTED" and is recorded in the steps file. No environment variable changes it.
# A Gate E run counts only if it exits 0 AND appended a result line ending in `| PASS` to --gate-e-result.
#
# The previous run directory is never deleted: before the start it is renamed to RUN_DIR.prev-<UTC timestamp>.
# Records: LOG_DIR/steps (one line per step with its exit code and UTC time), stop.log, install.log, gate-e.log, run.log, start.log.
# The server runs detached under `agent-lease acquire`; its holder PID is written to RUN_DIR/lease.pid. "restarted" is printed only
# after /health answered while that holder was still alive.
# Interrupt guarantee: SIGINT/SIGTERM at any point after the launch command is issued stops the start. The window sets a cancel
# flag in the run dir (checked by the launcher right before it execs the lease program), kills the launcher, waits for it, and
# stops and group-kills the holder when lease.pid exists. If the lease program had already begun running in the instant of the
# interrupt, lease.pid names it and it is stopped; a start that began acquiring a lease in that instant may still need
# `agent-lease release` by hand (the lease TTL also bounds it).
set -u

usage() { sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
die() { echo "lab-window: $*" >&2; exit "${2:-2}"; }

RELEASE="" CONFIG="" RUNDIR="" WORKROOT="" MODELROOT="" LOGDIR="" NAME="" STOPROOT="" SKIPSTOP=0
GATE_E_SCRIPT="" IBUNDLE="" ITAG="" IROOT="" GATE="" GATERES="" RUNCMD="" RUNTO=3300 PORT="" LRES=gpu LTTL=12h HTO=1800 NORESTART=0
# every value option needs its value: checked before the shift, so a missing value is an error, never a loop
takes() { [ "$1" -ge 2 ] || { echo "lab-window: option $2 needs a value" >&2; usage; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --release-root|--config|--run-dir|--work-root|--model-root|--log-dir|--name|--stop-root|--install-bundle|--install-tag|--install-root|--gate-e|--gate-e-result|--test-gate-e-script|--run|--run-timeout|--port|--lease-resource|--lease-ttl|--health-timeout)
      takes $# "$1"
      case "$1" in
        --release-root) RELEASE=$2 ;; --config) CONFIG=$2 ;; --run-dir) RUNDIR=$2 ;; --work-root) WORKROOT=$2 ;;
        --model-root) MODELROOT=$2 ;; --log-dir) LOGDIR=$2 ;; --name) NAME=$2 ;; --stop-root) STOPROOT=$2 ;;
        --install-bundle) IBUNDLE=$2 ;; --install-tag) ITAG=$2 ;; --install-root) IROOT=$2 ;; --gate-e) GATE=$2 ;;
        --gate-e-result) GATERES=$2 ;; --test-gate-e-script) GATE_E_SCRIPT=$2 ;; --run) RUNCMD=$2 ;; --run-timeout) RUNTO=$2 ;; --port) PORT=$2 ;;
        --lease-resource) LRES=$2 ;; --lease-ttl) LTTL=$2 ;; --health-timeout) HTO=$2 ;;
      esac
      shift 2 ;;
    --skip-stop) SKIPSTOP=1; shift ;;
    --no-restart) NORESTART=1; shift ;;
    -h|--help) usage ;;
    *) echo "lab-window: unknown option: $1" >&2; usage ;;
  esac
done

for v in RELEASE CONFIG RUNDIR WORKROOT MODELROOT LOGDIR; do
  [ -n "${!v}" ] || { echo "lab-window: missing required option for $v" >&2; usage; }
done
[ -n "${ROCM_PATH:-}" ] || die "ROCM_PATH is not set"
export ROCM_PATH HIP_PATH=${HIP_PATH:-$ROCM_PATH}
[ -f "$CONFIG" ] || die "config not found: $CONFIG"
[ -n "$NAME" ] || NAME=$(basename "$CONFIG" .yaml)
[ -n "$STOPROOT" ] || STOPROOT=$RELEASE
case "$HTO" in *[!0-9]*|"") die "--health-timeout must be a positive integer" ;; esac
case "$RUNTO" in *[!0-9]*|"") die "--run-timeout must be a positive integer" ;; esac
[ "$HTO" -gt 0 ] && [ "$RUNTO" -gt 0 ] || die "--health-timeout and --run-timeout must be positive integers"
if [ -n "$IBUNDLE$ITAG$IROOT" ]; then
  [ -n "$IBUNDLE" ] && [ -n "$ITAG" ] && [ -n "$IROOT" ] || die "--install-bundle, --install-tag and --install-root go together"
fi
[ -z "$GATE" ] || [ -n "$GATERES" ] || die "--gate-e needs --gate-e-result"
if [ -z "$PORT" ]; then
  PORT=$(sed -n 's/^[[:space:]]*port:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$CONFIG" | head -1)
fi
[ -n "$PORT" ] || die "no port: give --port or a port: line in the config"
case "$PORT" in *[!0-9]*) die "bad --port" ;; esac

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || die "cannot resolve the script directory"
GATE_SUBST=0
if [ -n "$GATE_E_SCRIPT" ]; then GATE_SUBST=1; else GATE_E_SCRIPT=$HERE/gate-e.sh; fi
mkdir -p "$LOGDIR" || die "cannot create $LOGDIR"
STEPS=$LOGDIR/steps
stamp() { date -u +%Y%m%dT%H%M%SZ; }
# the step record is the execution record: a write that fails ends the window
rec() { printf '%s\n' "$1" >> "$STEPS" || { echo "lab-window: cannot write $STEPS" >&2; exit 1; }; }
step() { rec "$1 rc=$2 $(stamp)"; }
fail() { step "$1" "$2"; echo "lab-window: step '$1' failed (rc $2); window stopped, nothing after it ran. See $LOGDIR" >&2
         [ "$NORESTART" -eq 1 ] || echo "lab-window: the server was NOT restarted (production stays down)" >&2; exit 1; }
zzz() { sleep "$1" || { echo "lab-window: sleep failed" >&2; exit 1; }; }
rec "window $(stamp)"
HOLDER=""
LAUNCHER=""
STARTING=0
kill_holder() {   # stop the holder named by lease.pid: its whole group when it leads one, else just the pid
  [ -n "$HOLDER" ] || HOLDER=$(cat "$RUNDIR/lease.pid" 2>/dev/null)
  if [ -n "$HOLDER" ] && kill -0 "$HOLDER" 2>/dev/null; then
    if [ "$(ps -o pgid= -p "$HOLDER" 2>/dev/null | tr -d ' ')" = "$HOLDER" ]; then kill -- "-$HOLDER" 2>/dev/null
    else kill "$HOLDER" 2>/dev/null; fi        # never signal a group the holder does not lead (it could be the caller's)
  fi
}
cleanup_start() {
  # An interrupt during startup: stop what this window launched, so nothing detached is left behind.
  trap - INT TERM
  if [ "$STARTING" -eq 1 ]; then
    echo "lab-window: interrupted during startup: stopping the server this window launched" >&2
    # cancellation handshake: the flag stops a launcher that has not yet exec'd the lease program; the holder (its pid is in
    # lease.pid once published) is stopped first with its whole group, then the launcher is killed and waited for, then lease.pid is
    # read again for a holder published in the meantime
    : > "$RUNDIR/cancel" 2>/dev/null
    "$RELEASE/radiance_home/bin/bc-serve" stop --run-dir "$RUNDIR" >> "$LOGDIR/start.log" 2>&1
    kill_holder
    [ -z "$LAUNCHER" ] || kill "$LAUNCHER" 2>/dev/null
    for _ in $(seq 1 30); do
      { [ -z "$LAUNCHER" ] || ! kill -0 "$LAUNCHER" 2>/dev/null; } && break
      sleep 0.1
    done
    kill_holder
    rec "interrupted-during-startup holder=${HOLDER:-none} $(stamp)"
  fi
  exit 130
}
trap cleanup_start INT TERM

# 1. stop
if [ "$SKIPSTOP" -eq 0 ]; then
  BSTOP=$STOPROOT/radiance_home/bin/bc-serve
  [ -x "$BSTOP" ] || fail stop 127
  "$BSTOP" stop --run-dir "$RUNDIR" > "$LOGDIR/stop.log" 2>&1; rc=$?
  [ $rc -eq 0 ] || fail stop $rc
  step stop 0
  zzz "${LAB_WINDOW_SETTLE:-8}"
fi

# 2. install and Gate E
if [ -n "$IBUNDLE" ]; then
  ARCS=("$IBUNDLE"/*.tar.gz); RECS=("$IBUNDLE"/*.receipt.json)
  if [ "${#ARCS[@]}" -ne 1 ] || [ ! -f "${ARCS[0]}" ] || [ "${#RECS[@]}" -ne 1 ] || [ ! -f "${RECS[0]}" ]; then
    echo "lab-window: $IBUNDLE needs exactly one *.tar.gz and one *.receipt.json" > "$LOGDIR/install.log"; fail install 2
  fi
  ARC=${ARCS[0]}; REC=${RECS[0]}
  X=$(mktemp -d "$LOGDIR/extract.XXXXXX") || fail install 1
  ( tar -xzf "$ARC" -C "$X" && "$X/radiance_home/bin/bc-release" install --tag "$ITAG" --record "$REC" --archive "$ARC" \
      --root "$IROOT" --sdk "$ROCM_PATH" ) > "$LOGDIR/install.log" 2>&1; rc=$?
  rm -rf "$X"
  [ $rc -eq 0 ] || fail install $rc
  step install 0
fi
if [ -n "$GATE" ]; then
  if [ "$GATE_SUBST" -eq 1 ]; then
    echo "lab-window: GATE E SUBSTITUTED by $GATE_E_SCRIPT (test-only option); this is not a qualification" >&2
    rec "GATE E SUBSTITUTED by $GATE_E_SCRIPT $(stamp)"
  fi
  before=$(wc -l < "$GATERES" 2>/dev/null || echo 0)
  timeout 1500 bash "$GATE_E_SCRIPT" "$GATE" --wait --result "$GATERES" > "$LOGDIR/gate-e.log" 2>&1; rc=$?
  [ $rc -eq 0 ] || fail gate-e $rc
  after=$(wc -l < "$GATERES" 2>/dev/null || echo 0)
  if [ "$after" -le "$before" ] || ! tail -n 1 "$GATERES" | grep -Eq '\| PASS[[:space:]]*$'; then
    echo "lab-window: Gate E exited 0 but left no new result line ending in '| PASS' in $GATERES" >&2; fail gate-e 3
  fi
  step gate-e 0
fi

# 3. one command on the freed cards
if [ -n "$RUNCMD" ]; then
  timeout "$RUNTO" bash -c "$RUNCMD" > "$LOGDIR/run.log" 2>&1; rc=$?
  [ $rc -eq 0 ] || fail run $rc
  step run 0
fi
[ "$NORESTART" -eq 0 ] || { echo "lab-window: done, server left down (--no-restart)"; exit 0; }

# 4. start: keep the previous run, never delete it
BSTART=$RELEASE/radiance_home/bin/bc-serve
[ -x "$BSTART" ] || fail start 127
if [ -e "$RUNDIR" ]; then
  PREV=$RUNDIR.prev-$(stamp)
  mv "$RUNDIR" "$PREV" || fail archive-run-dir 1
  step "archive-run-dir -> $(basename "$PREV")" 0
fi
mkdir -p "$RUNDIR" || fail start 1
STARTING=1
# The holder records its OWN pid (exec keeps it), so the pid is right whether or not setsid had to fork (it forks when this script
# leads its process group, and then `$!` would name the launcher, not the holder).
setsid nohup bash -c 'echo $$ > "$1" || exit 1; [ ! -e "$2" ] || exit 0; shift 2; exec "$@"' lab-window "$RUNDIR/lease.pid" "$RUNDIR/cancel" \
  agent-lease acquire "$LRES" --ttl "$LTTL" --purpose "lab-window $NAME" -- \
  "$BSTART" serve "$NAME" --native-config "$CONFIG" --model-root "$MODELROOT" --run-dir "$RUNDIR" --work-root "$WORKROOT" \
  > "$LOGDIR/start.log" 2>&1 < /dev/null &
LAUNCHER=$!
for _ in $(seq 1 100); do
  HOLDER=$(cat "$RUNDIR/lease.pid" 2>/dev/null); [ -n "$HOLDER" ] && break
  zzz 0.1
done
[ -n "$HOLDER" ] || { STARTING=0; fail lease-pid 1; }

# readiness of THIS start: holder alive + session.json `running` + live engine pid under the holder + /health
alive() {     # alive PID: exists and is not a zombie (a dead child waiting to be reaped still answers kill -0)
  local st
  kill -0 "$1" 2>/dev/null || return 1
  st=$(sed -n 's/^State:[[:space:]]*\(.\).*/\1/p' "/proc/$1/status" 2>/dev/null) || return 1
  [ -n "$st" ] && [ "$st" != Z ]           # a failed or empty status read is "not alive", never "alive"
}
descends() {   # descends PID ANCESTOR: ANCESTOR is PID or one of its parents
  local p=$1 i=0
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null && [ $i -lt 64 ]; do
    [ "$p" = "$2" ] && return 0
    p=$(sed -n 's/^PPid:[[:space:]]*//p' "/proc/$p/status" 2>/dev/null); i=$((i + 1))
  done
  return 1
}
owner_ok() {
  local sj=$RUNDIR/session.json eng
  [ -f "$sj" ] || return 1
  # ONE read of session.json: the state and the engine pid come from the same snapshot. The CURRENT state must be running (a
  # stopping or stopped session with a historical running event is not ready).
  eng=$(python3 - "$sj" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    ev = d.get("events", [])
except (OSError, ValueError):
    sys.exit(1)
if d.get("state") != "running" or not any(e.get("kind") == "running" for e in ev):
    sys.exit(1)
pids = [e["pid"] for e in ev if e.get("kind") == "started" and e.get("role") == "engine" and isinstance(e.get("pid"), int)]
if not pids:
    sys.exit(1)
print(pids[-1])
PY
  ) || return 1
  [ -n "$eng" ] && alive "$eng" && descends "$eng" "$HOLDER"
}
t0=$SECONDS
while :; do
  if ! kill -0 "$HOLDER" 2>/dev/null; then
    echo "lab-window: the lease/server process exited before this start was ready (denied or stale lease, or bc-serve failed; see $LOGDIR/start.log)" >&2
    STARTING=0; fail health 1
  fi
  if owner_ok && curl -fsS -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
    # the LAST check before reporting: the engine and session must still be this start's, and running now
    if owner_ok && kill -0 "$HOLDER" 2>/dev/null; then break; fi
    echo "lab-window: the engine or session changed while /health was answering (not running, or the engine is gone)" >&2
    STARTING=0; fail health 1
  fi
  if [ $((SECONDS - t0)) -ge "$HTO" ]; then
    echo "lab-window: this start was not ready within ${HTO}s (no running session of this run, or no /health); the holder (pid $HOLDER) is left running for inspection, pid in $RUNDIR/lease.pid" >&2
    STARTING=0; fail health 1
  fi
  zzz "${LAB_WINDOW_POLL:-5}"
done
STARTING=0
step "start holder=$HOLDER owner=verified health=ok after $((SECONDS - t0))s" 0
echo "lab-window: restarted $NAME on port $PORT (holder pid $HOLDER, run dir $RUNDIR)"
exit 0
