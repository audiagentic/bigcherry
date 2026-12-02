#!/bin/bash
# run-exact2.sh NAME CONFIG MODE KV_MIB : one lease, guard, stock power
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUNS="${RUNS:?RUNS: folder for run output}"; BUILD="${BUILD:-}"; ARMS="${ARMS:-$F}"; CONFIGS="${CONFIGS:?CONFIGS: folder holding the named config}"; : "${FREE_GATE_MIB:?FREE_GATE_MIB: MemFree needed (MiB) before a start}"; export FREE_GATE_MIB
cd "${REPO_ROOT:?REPO_ROOT: the repository root}" || exit 1

[ -e $RUNS/$1 ] && { echo "runs/$1 exists"; exit 3; }
bash $F/powercheck.sh > $RUNS/$1.power 2>&1 || { cat $RUNS/$1.power; echo "NOT STARTED: power not stock"; exit 4; }
agent-lease acquire gpu --ttl 90m --est 40m --purpose "RSC30 restore correctness at stock $1" --wait -- \
  python3 $F/guard.py $RUNS/$1.mem "$RUNS/$1/server" ${BUILD:?BUILD}/radiance_home/bin/bc-serve -- \
  python3 $F/exact2.py ${BUILD:?BUILD} $ARMS/$2 $RUNS/$1 $3
rc=$?; echo "run-exact2 rc=$rc"; exit $rc
