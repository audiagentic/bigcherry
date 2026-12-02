#!/bin/bash
# run-prod.sh NAME MODES TTL [REF] [CONVS]: the installed production release, its config with only the port changed,
# one gpu lease. Refuses to start if any GPU process is running.
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUNS="${RUNS:?RUNS: folder for run output}"; BUILD="${BUILD:-}"; ARMS="${ARMS:-$F}"; CONFIGS="${CONFIGS:?CONFIGS: folder holding the named config}"; : "${FREE_GATE_MIB:?FREE_GATE_MIB: MemFree needed (MiB) before a start}"; export FREE_GATE_MIB
B="${RELEASE:?RELEASE: the installed release folder}"
cd "${REPO_ROOT:?REPO_ROOT: the repository root}" || exit 1

[ -e $RUNS/$1 ] && { echo "runs/$1 exists"; exit 3; }
sha256sum -c ${PROD:?PROD}/release.sha256 || exit 5
echo "cards before start:"; rocm-smi --showpids 2>/dev/null | grep -A3 'KFD Processes'; agent-lease cards
rocm-smi --showpids 2>/dev/null | grep -q 'No KFD PIDs currently running' || { echo "NOT STARTED: a GPU process is running"; exit 6; }
agent-lease acquire gpu --ttl $3 --est 15m --purpose "RSC30 production release repeat+recall $1" --wait -- \
  python3 $F/guard.py $RUNS/$1.mem "$RUNS/$1/server" $B/radiance_home/bin/bc-serve -- \
  python3 $F/recall/recall.py $B ${PROD:?PROD}/configs ${NATIVE:-${PROD:?PROD}/configs/qwen27b-tp3-long-q8.yaml} $RUNS/$1 $2 ${4:--} ${5:-6}
rc=$?; echo "run-prod rc=$rc"; exit $rc
