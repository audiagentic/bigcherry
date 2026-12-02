#!/bin/bash
# run-arm5.sh NAME CONFIG LEASE "BDF BDF ...": five managed starts, tier off, drafter off, stock power. Each start
# stops the series unless the engine served exactly the given BDFs, at 0 mV and without the 210 W cap.
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUNS="${RUNS:?RUNS: folder for run output}"; BUILD="${BUILD:-}"; ARMS="${ARMS:-$F}"; CONFIGS="${CONFIGS:?CONFIGS: folder holding the named config}"; : "${FREE_GATE_MIB:?FREE_GATE_MIB: MemFree needed (MiB) before a start}"; export FREE_GATE_MIB
B=${BUILD:?BUILD}; N=$1; C=$2; LEASE=gpu; WANT="0000:03:00.0 0000:06:00.0 0000:09:00.0"; XTX=$3; R97=$4
for i in 1 2 3 4 5; do
  [ $i = 1 ] && REF= || REF=$N-1
  echo "=== $N start $i $(date -u +%H:%M:%S)"
  bash $F/powercheck.sh > $RUNS/$N-$i.power 2>&1 || { cat $RUNS/$N-$i.power; echo "STOP: power not stock before start"; exit 4; }
  (cd "${REPO_ROOT:?REPO_ROOT: the repository root}" && 
   agent-lease acquire $LEASE --ttl 40m --est 10m --purpose "RSC30 repeatability $N-$i" --wait -- \
     python3 $F/guard.py $RUNS/$N-$i.mem "$RUNS/$N-$i/server" $B/radiance_home/bin/bc-serve -- \
     python3 $F/repeat.py $B $ARMS/$C $RUNS/$N-$i 40 ${REF:+$RUNS/$REF}) > $RUNS/$N-$i.log 2>&1 || { echo "STOP: start failed"; tail -5 $RUNS/$N-$i.log; exit 1; }
  L=$(ls $RUNS/$N-$i/server/engine-*.log)
  GOT=$(grep -oE 'card (0000:[0-9a-f:.]+) +rank' $L | awk '{print $2}' | sort | tr '\n' ' ')
  echo "served: $GOT"; [ "$GOT" = "$(echo $WANT | tr ' ' '\n' | sort | tr '\n' ' ')" ] || { echo "STOP: served cards differ from $WANT"; exit 6; }
  grep -qE -- '--num-speculative-tokens +0 ' $L || { echo "STOP: drafter not shown off"; exit 2; }
  grep -E "^I +power " $L; grep -h "power profile" $RUNS/$N-$i/serve.log
  P=$(grep -E "^I +power " $L | head -3 | grep -oE "cap [0-9]+ W|voltage offset -?[0-9]+ mV" | tr "\n" " "); echo "power: $P"
  [ "$P" = "cap 303 W voltage offset $XTX mV cap 303 W voltage offset $XTX mV $R97 " ] || { echo "STOP: power not as intended"; exit 5; }
  [ -z "$5" ] || grep -qF -- "$5" $RUNS/$N-$i/serve.log || { echo "STOP: serve.log apply line lacks: $5"; exit 7; }
  grep SUMMARY $RUNS/$N-$i.log
  [ $i = 5 ] || sleep 60
done
echo ALL-DONE
