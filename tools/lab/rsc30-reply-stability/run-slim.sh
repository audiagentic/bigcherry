#!/bin/bash
# run-slim.sh NAME CONFIG STARTS ORDER XTX_MV R97_STR APPLY_STR [STOP] : STARTS slim screens, each its own lease, checks as run-pow5.sh
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUNS="${RUNS:?RUNS: folder for run output}"; BUILD="${BUILD:-}"; ARMS="${ARMS:-$F}"; CONFIGS="${CONFIGS:?CONFIGS: folder holding the named config}"; : "${FREE_GATE_MIB:?FREE_GATE_MIB: MemFree needed (MiB) before a start}"; export FREE_GATE_MIB
B=${BUILD:?BUILD}; N=$1; C=$2; S=$3; ORD=$4; XTX=$5; R97=$6; APPLY=$7; STOP=$8
for i in $(seq 1 $S); do
  echo "=== $N start $i $(date -u +%H:%M:%S)"
  bash $F/powercheck.sh > $RUNS/$N-$i.power 2>&1 || { cat $RUNS/$N-$i.power; echo "STOP: power not stock before start"; exit 4; }
  (cd "${REPO_ROOT:?REPO_ROOT: the repository root}" && 
   agent-lease acquire gpu --ttl 15m --est 5m --purpose "RSC30 slim screen $N-$i" --wait -- \
     python3 $F/guard.py $RUNS/$N-$i.mem "$RUNS/$N-$i/server" $B/radiance_home/bin/bc-serve -- \
     bash $F/slim-wrap.sh $RUNS/$N-$i.watts python3 $F/slim.py $B $ARMS/$C $RUNS/$N-$i ${REF:-$RUNS/stockp-1} "$ORD" $STOP ${BASE:+--base $BASE}) > $RUNS/$N-$i.log 2>&1 || { echo "STOP: start failed"; tail -5 $RUNS/$N-$i.log; exit 1; }
  L=$(ls $RUNS/$N-$i/server/engine-*.log)
  GOT=$(grep -oE 'card (0000:[0-9a-f:.]+) +rank' $L | awk '{print $2}' | sort | tr '\n' ' ')
  [ "$GOT" = "0000:03:00.0 0000:06:00.0 0000:09:00.0 " ] || { echo "STOP: served cards differ: $GOT"; exit 6; }
  P=$(grep -E "^I +power " $L | head -3 | grep -oE "cap [0-9]+ W|voltage offset -?[0-9]+ mV" | tr "\n" " "); echo "power: $P"
  [ "$P" = "cap 303 W voltage offset $XTX mV cap 303 W voltage offset $XTX mV $R97 " ] || { echo "STOP: power not as intended"; exit 5; }
  [ -z "$APPLY" ] || grep -qF -- "$APPLY" $RUNS/$N-$i/serve.log || { echo "STOP: serve.log apply line lacks: $APPLY"; exit 7; }
  grep -E "^req |SLIM|STOP-ON" $RUNS/$N-$i.log
  [ -f $RUNS/$N-$i.watts.summary.json ] && python3 -c "import json;d=json.load(open('$RUNS/$N-$i.watts.summary.json'));print('watts',{g:(v['watts_mean'],v['watts_peak'],v['gfx_mhz_mean']) for g,v in d.items()})"
  [ -n "$STOP" ] && [ -f $RUNS/$N-$i/DEVIATES ] && { echo "SERIES-STOP: deviation in start $i"; exit 9; }
  [ $i = $S ] || sleep 60
done
echo ALL-DONE
