#!/bin/bash
# sstart.sh NAME CONFIG XTX_MV R97_STR APPLY_STR KIND SERIES : one full-driver start (both passes), no sampler, own lease, usual checks
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUNS="${RUNS:?RUNS: folder for run output}"; BUILD="${BUILD:-}"; ARMS="${ARMS:-$F}"; CONFIGS="${CONFIGS:?CONFIGS: folder holding the named config}"; : "${FREE_GATE_MIB:?FREE_GATE_MIB: MemFree needed (MiB) before a start}"; export FREE_GATE_MIB; B=${BUILD:?BUILD}; N=$1; C=$2; XTX=$3; R97=$4; APPLY=$5; K=$6; S=$7
bash $F/powercheck.sh > $RUNS/$N.power 2>&1 || { echo "STOP: power not stock before $N"; exit 4; }
(cd "${REPO_ROOT:?REPO_ROOT: the repository root}" && 
 agent-lease acquire gpu --ttl 40m --est 10m --purpose "RSC30 series $S $N" --wait -- \
   python3 $F/guard.py $RUNS/$N.mem "$RUNS/$N/server" $B/radiance_home/bin/bc-serve -- \
   env REPEAT_PASSES=A python3 $F/repeat.py $B $ARMS/$C $RUNS/$N 40 $RUNS/stockp-1) > $RUNS/$N.log 2>&1 || { echo "STOP: $N failed"; tail -4 $RUNS/$N.log; exit 1; }
L=$(ls $RUNS/$N/server/engine-*.log)
GOT=$(grep -oE 'card (0000:[0-9a-f:.]+) +rank' $L | awk '{print $2}' | sort | tr '\n' ' ')
[ "$GOT" = "0000:03:00.0 0000:06:00.0 0000:09:00.0 " ] || { echo "STOP: served cards differ: $GOT"; exit 6; }
P=$(grep -E "^I +power " $L | head -3 | grep -oE "cap [0-9]+ W|voltage offset -?[0-9]+ mV" | tr "\n" " ")
[ "$P" = "cap 303 W voltage offset $XTX mV cap 303 W voltage offset $XTX mV $R97 " ] || { echo "STOP: power not as intended: $P"; exit 5; }
grep -qF -- "$APPLY" $RUNS/$N/serve.log || { echo "STOP: serve.log apply line lacks: $APPLY"; exit 7; }
python3 $F/analyze_start.py $N $K $S
