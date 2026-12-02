#!/bin/bash
# run-one.sh BUILD NAME CONFIG TIER(on|off) [REF] : one two-pass 6 x 40K repeatability run under its own gpu lease
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUNS="${RUNS:?RUNS: folder for run output}"; BUILD="${BUILD:-}"; ARMS="${ARMS:-$F}"; CONFIGS="${CONFIGS:?CONFIGS: folder holding the named config}"; : "${FREE_GATE_MIB:?FREE_GATE_MIB: MemFree needed (MiB) before a start}"; export FREE_GATE_MIB
cd "${REPO_ROOT:?REPO_ROOT: the repository root}" || exit 1

[ -e $RUNS/$2 ] && { echo "runs/$2 exists"; exit 3; }
agent-lease acquire gpu --ttl 40m --est 10m --purpose "RSC30 repeatability $2 ($3)" --wait -- \
  python3 $F/guard.py $RUNS/$2.mem "$RUNS/$2/server" $1/radiance_home/bin/bc-serve -- \
  python3 $F/repeat.py $1 $ARMS/$3 $RUNS/$2 40 ${5:+$RUNS/$5}
rc=$?; echo "run-one rc=$rc"; exit $rc
