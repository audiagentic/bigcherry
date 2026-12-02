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
# The previous run directory is never deleted: before the start it is renamed to RUN_DIR.prev-<UTC timestamp>.
# Records: LOG_DIR/steps (one line per step with its exit code and UTC time), stop.log, install.log, gate-e.log, run.log, start.log.
# The server runs detached under `agent-lease acquire`; its holder PID is written to RUN_DIR/lease.pid. "restarted" is printed only
# after /health answered while that holder was still alive.
set -u

usage() { sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
die() { echo "lab-window: $*" >&2; exit "${2:-2}"; }

RELEASE="" CONFIG="" RUNDIR="" WORKROOT="" MODELROOT="" LOGDIR="" NAME="" STOPROOT="" SKIPSTOP=0
IBUNDLE="" ITAG="" IROOT="" GATE="" GATERES="" RUNCMD="" RUNTO=3300 PORT="" LRES=gpu LTTL=12h HTO=1800 NORESTART=0
while [ $# -gt 0 ]; do
  case "$1" in
    --release-root) RELEASE=${2:-}; shift 2 ;;
    --config) CONFIG=${2:-}; shift 2 ;;
    --run-dir) RUNDIR=${2:-}; shift 2 ;;
    --work-root) WORKROOT=${2:-}; shift 2 ;;
    --model-root) MODELROOT=${2:-}; shift 2 ;;
    --log-dir) LOGDIR=${2:-}; shift 2 ;;
    --name) NAME=${2:-}; shift 2 ;;
    --stop-root) STOPROOT=${2:-}; shift 2 ;;
    --skip-stop) SKIPSTOP=1; shift ;;
    --install-bundle) IBUNDLE=${2:-}; shift 2 ;;
    --install-tag) ITAG=${2:-}; shift 2 ;;
    --install-root) IROOT=${2:-}; shift 2 ;;
    --gate-e) GATE=${2:-}; shift 2 ;;
    --gate-e-result) GATERES=${2:-}; shift 2 ;;
    --run) RUNCMD=${2:-}; shift 2 ;;
    --run-timeout) RUNTO=${2:-}; shift 2 ;;
    --port) PORT=${2:-}; shift 2 ;;
    --lease-resource) LRES=${2:-}; shift 2 ;;
    --lease-ttl) LTTL=${2:-}; shift 2 ;;
    --health-timeout) HTO=${2:-}; shift 2 ;;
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
case "$HTO$RUNTO" in *[!0-9]*|"") die "--health-timeout and --run-timeout must be positive integers" ;; esac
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

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$LOGDIR" || die "cannot create $LOGDIR"
STEPS=$LOGDIR/steps
stamp() { date -u +%Y%m%dT%H%M%SZ; }
step() { echo "$1 rc=$2 $(stamp)" >> "$STEPS"; }
fail() { step "$1" "$2"; echo "lab-window: step '$1' failed (rc $2); window stopped, nothing after it ran. See $LOGDIR" >&2
         [ "$NORESTART" -eq 1 ] || echo "lab-window: the server was NOT restarted" >&2; exit 1; }
echo "window $(stamp)" >> "$STEPS"

# 1. stop
if [ "$SKIPSTOP" -eq 0 ]; then
  BSTOP=$STOPROOT/radiance_home/bin/bc-serve
  [ -x "$BSTOP" ] || fail stop 127
  "$BSTOP" stop --run-dir "$RUNDIR" > "$LOGDIR/stop.log" 2>&1; rc=$?
  [ $rc -eq 0 ] || fail stop $rc
  step stop 0
  sleep "${LAB_WINDOW_SETTLE:-8}"
fi

# 2. install and Gate E
if [ -n "$IBUNDLE" ]; then
  ARC=$(ls "$IBUNDLE"/*.tar.gz 2>/dev/null); REC=$(ls "$IBUNDLE"/*.receipt.json 2>/dev/null)
  [ "$(echo "$ARC" | wc -w)" -eq 1 ] && [ "$(echo "$REC" | wc -w)" -eq 1 ] || { echo "lab-window: $IBUNDLE needs exactly one *.tar.gz and one *.receipt.json" > "$LOGDIR/install.log"; fail install 2; }
  X=$(mktemp -d "$LOGDIR/extract.XXXXXX") || fail install 1
  ( tar -xzf "$ARC" -C "$X" && "$X/radiance_home/bin/bc-release" install --tag "$ITAG" --record "$REC" --archive "$ARC" \
      --root "$IROOT" --sdk "$ROCM_PATH" ) > "$LOGDIR/install.log" 2>&1; rc=$?
  rm -rf "$X"
  [ $rc -eq 0 ] || fail install $rc
  step install 0
fi
if [ -n "$GATE" ]; then
  timeout 1500 bash "$HERE/gate-e.sh" "$GATE" --wait --result "$GATERES" > "$LOGDIR/gate-e.log" 2>&1; rc=$?
  [ $rc -eq 0 ] || fail gate-e $rc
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
setsid nohup agent-lease acquire "$LRES" --ttl "$LTTL" --purpose "lab-window $NAME" -- \
  "$BSTART" serve "$NAME" --native-config "$CONFIG" --model-root "$MODELROOT" --run-dir "$RUNDIR" --work-root "$WORKROOT" \
  > "$LOGDIR/start.log" 2>&1 < /dev/null &
HOLDER=$!
echo "$HOLDER" > "$RUNDIR/lease.pid"
t0=$SECONDS
while :; do
  if ! kill -0 "$HOLDER" 2>/dev/null; then
    echo "lab-window: the lease/server process exited before /health answered (see $LOGDIR/start.log)" >&2; fail health 1
  fi
  if curl -fsS -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then break; fi
  [ $((SECONDS - t0)) -lt "$HTO" ] || { echo "lab-window: /health did not answer within ${HTO}s; the holder (pid $HOLDER) is left running for inspection" >&2; fail health 1; }
  sleep "${LAB_WINDOW_POLL:-5}"
done
kill -0 "$HOLDER" 2>/dev/null || fail health 1
step "start holder=$HOLDER health=ok after $((SECONDS - t0))s" 0
echo "lab-window: restarted $NAME on port $PORT (holder pid $HOLDER, run dir $RUNDIR)"
exit 0
