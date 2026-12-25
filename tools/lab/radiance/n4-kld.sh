#!/bin/bash
# N4 quality gate: KLD / top-1 of the helper layout against a reference recorded from installed main, with main's own helper
# arm as the noise floor. One script, three steps, each a bc-serve quality run (what `bigcherry` engine adapters launch), on
# the cards it names; run it inside one GPU window (the R9700 and the XTX pair and the 6900 XT: lease `gpu`).
#
#   record   MAIN engine, R9700 alone (no helper): the reference (tools/lab/radiance/native-arms/n4-kld/reference-r9700.yaml)
#   floor    MAIN engine, the four-card helper layout (private lane): its distance to the reference is what the layout and
#            the helper split cost without N4
#   n4       N4 engine, the same layout (helper lane = native executor): must sit inside the floor
# bc-serve quality takes no --kld-top: the reference form is the engine's own (top-64 plus tail in recorded references).
# KL mode is prefill-only: 64-row steps all go through the helpers' large lane, one sequence, no speculation. The combine
# rounding (fmaf in the private reduce against mul+add in the native gather) is exercised; the decode small lane is not.
#
# Usage: n4-kld.sh OUT_DIR [step ...]      steps: record floor n4 compare (default: all)
#   MAIN_HOME  installed main release dir   (required)
#   N4_HOME    the N4 build dir             (required)
#   CORPUS     jsonl corpus                 (required; copy it first, the work root is cleaned)
#   BC_MODEL_ROOT  model root               (required)
set -u
OUT=${1:?usage: n4-kld.sh OUT_DIR [step ...]}; shift
STEPS=${*:-record floor n4 compare}
HERE=$(cd "$(dirname "$0")" && pwd)
MAIN_HOME=${MAIN_HOME:?set MAIN_HOME}
N4_HOME=${N4_HOME:?set N4_HOME}
CORPUS=${CORPUS:?set CORPUS}
export BC_MODEL_ROOT=${BC_MODEL_ROOT:?set BC_MODEL_ROOT}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); cp -n "$CORPUS" "$OUT/corpus.jsonl"
REF=$OUT/ref
ARMS=$HERE/native-arms/n4-kld
# @layouts/heat/... resolves beside the YAML's parent folder; the committed heat tables live in layouts/radiance/heat, so the
# run's copy of the layout YAML names them absolutely
HEAT=$(cd "$HERE/../../../layouts/radiance/heat" && pwd)
sed "s#@layouts/heat/#$HEAT/#g" "$ARMS/helper-4gpu.yaml" > "$OUT/helper-4gpu.run.yaml"
LAYOUT=$OUT/helper-4gpu.run.yaml
# a build directory is not a release prefix, so its arm names the config folder (the worktree's own) explicitly
CONFIGS=$(cd "$HERE/../../../layouts/radiance/production" && pwd)
q() {  # q HOME CONFIG NATIVE RUN_DIR LOG [--configs] -- extra args
  local home=$1 cfg=$2 nat=$3 run=$4 log=$5 cf=(); shift 5
  if [ "$1" = --configs ]; then cf=(--configs "$CONFIGS"); shift; fi
  shift   # --
  "$home/radiance_home/bin/bc-serve" quality "$cfg" --native-config "$nat" ${cf[@]+"${cf[@]}"} --model-root "$BC_MODEL_ROOT" \
    --engine-binary "$home/bin/radiance" --run-dir "$run" "$@" > "$log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) $log rc=$rc"
}
for s in $STEPS; do case $s in
  record) [ -n "$(ls -A "$REF" 2>/dev/null)" ] && { echo "reference at $REF is not empty: delete it to record again"; exit 2; }
          mkdir -p "$REF"
          q "$MAIN_HOME" flashnext-r9700 "$ARMS/reference-r9700.yaml" "$OUT/record.owner" "$OUT/record.log" -- \
            --kld-record "$REF" --kld-corpus "$OUT/corpus.jsonl" ;;
  floor)  q "$MAIN_HOME" flashnext-4gpu "$LAYOUT" "$OUT/floor.owner" "$OUT/floor.log" -- \
            --kld-ref "$REF" --kld-out "$OUT/floor.kld.json" ;;
  n4)     q "$N4_HOME" flashnext-4gpu "$LAYOUT" "$OUT/n4.owner" "$OUT/n4.log" --configs -- \
            --kld-ref "$REF" --kld-out "$OUT/n4.kld.json" ;;
  compare) python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
def pick(d, *keys):
    for k in keys:
        if k in d: return d[k]
for name in ("floor", "n4"):
    try: d = json.load(open(f"{out}/{name}.kld.json"))
    except Exception as e: print(name, "missing:", e); continue
    a = d["all"]; k = a["kld"]
    print(f"{name:6s} positions {a['positions']}  kld mean {k['mean']:.5f} median {k['median']:.5f} p99 {k['p99']:.4f} p99.9 {k['p99_9']:.4f}  top1 {a['top1_agreement']:.4f}  ppl ratio {a['ppl']['ratio']:.5f}")
PY
          ;;
  *) echo "unknown step $s"; exit 2 ;;
esac; done
