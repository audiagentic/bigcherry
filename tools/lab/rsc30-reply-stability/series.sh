#!/bin/bash
# series.sh TAG CAND_CONFIG CAND_R97_STR CAND_APPLY CAND_COUNT : interleaved S K C C K C C K C C K C C C C S (K = known-bad v100 control, C = candidate, S = stock reference)
F="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUNS="${RUNS:?RUNS: folder for run output}"; BUILD="${BUILD:-}"; ARMS="${ARMS:-$F}"; CONFIGS="${CONFIGS:?CONFIGS: folder holding the named config}"; : "${FREE_GATE_MIB:?FREE_GATE_MIB: MemFree needed (MiB) before a start}"; export FREE_GATE_MIB; T=$1; CC=$2; CR=$3; CA=$4; NC=${5:-10}
SER=series-$T; nc=0; nk=0; ns=0
start() { # kind
  case $1 in
    S) ns=$((ns+1)); bash $F/sstart.sh $T-S$ns arm-off-nodraft-stock.yaml 0 "cap 300 W voltage offset 0 mV" "power profile stock" S $SER;;
    K) nk=$((nk+1)); bash $F/sstart.sh $T-K$nk arm-r97-v100.yaml 0 "cap 210 W voltage offset -100 mV" "vddgfx_offset_mv=-100" K $SER;;
    C) nc=$((nc+1)); bash $F/sstart.sh $T-C$nc $CC 0 "$CR" "$CA" C $SER;;
  esac
}
for k in S K C C K C C K C C K C C C C S; do
  [ $k = C ] && [ $nc -ge $NC ] && continue
  start $k || { echo "SERIES STOP at $k (script check or failure)"; exit 1; }
  if [ $k = C ] && tail -1 $RUNS/$SER.jsonl | grep -q '"deviates": true'; then echo "CANDIDATE DEVIATES in $T-C$nc: arm stopped"; break; fi
  sleep 60
done
python3 - <<P
import json
rows=[json.loads(l) for l in open("$RUNS/$SER.jsonl")]
K=[r for r in rows if r["kind"]=="K"]; C=[r for r in rows if r["kind"]=="C"]; S=[r for r in rows if r["kind"]=="S"]
d=sum(r["deviates"] for r in K)
print("SERIES $T: controls detecting", d, "of", len(K), "| candidate deviating starts", sum(r["deviates"] for r in C), "of", len(C), "| stock deviating", sum(r["deviates"] for r in S), "of", len(S))
print("VALID" if d>=2 else "INCONCLUSIVE (controls did not detect >=2 of 4)")
P
echo SERIES-DONE
