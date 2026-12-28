#!/usr/bin/env bash
# Render one private native arm. A live invocation requires the caller's lease.
set -euo pipefail
: "${RELEASE:?installed release prefix}" "${OUT:?new evidence directory}"
layout=${1:?layout}
arm=${2:?arm}
lab=$(cd "$(dirname "$0")" && pwd)
case "$layout" in
  flashnext-4gpu|flashnext-4gpu-bf16i8) model=flashnext ;;
  glimmer15-tp3-iq8r-bf16i8) model=glimmer ;;
  qwen27b-tp3-long-q8) model=qwen27b ;;
  qwen4-tp2-xtx-iq8r) model=qwen4 ;;
  *) echo "unknown ENG22 layout" >&2; exit 2 ;;
esac
settings=()
set_model() { settings+=(--set "models.$model.$1"); }
case "$arm" in
  stock) ;;
  short2)
    [[ $model == glimmer ]] || exit 2
    set_model draft-short-from=2 ;;
  token|block|traversal) set_model draft-coupling=on; set_model "draft-verify=$arm" ;;
  window) set_model draft-window=adaptive ;;
  block-window) set_model draft-verify=block; set_model draft-window=adaptive ;;
  depth|load)
    set_model draft-verify=traversal
    set_model draft-depth=adaptive
    if [[ $arm == load ]]; then
      [[ $model == flashnext ]] || exit 2
      set_model num-speculative-tokens=4
      set_model draft-depth-load=on
    fi ;;
  mtp3|mtp4)
    [[ $model == flashnext ]] || exit 2
    set_model draft-hybrid=off
    set_model "num-speculative-tokens=${arm#mtp}" ;;
  *) echo "unknown ENG22 arm" >&2; exit 2 ;;
esac
mkdir "$OUT"
configs=${CONFIGS:-$RELEASE/configs}
python3 "$lab/arm_yaml.py" --bundle-root "$configs/.." --base "$configs/$layout.yaml" --out "$OUT/arm.yaml" \
  --set x-bigcherry.power.profile=stock "${settings[@]}"
if [[ ${3:-} == --render-only ]]; then exit 0; fi
[[ $# == 2 && ${AGENT_LEASE:-} == gpu ]] || { echo "expected gpu lease" >&2; exit 2; }
: "${BC_MODEL_ROOT:?model directory}" "${STATE:?private serving work root}"
bs="$RELEASE/radiance_home/bin/bc-serve"
port=$(awk '/^  port: / { print $2; exit }' "$OUT/arm.yaml")
[[ $port =~ ^[0-9]+$ ]] || exit 2
stop() { "$bs" stop --run-dir "$OUT/run" >>"$OUT/session.log" 2>&1 || exit 1; }
trap stop EXIT
"$bs" start "$layout" --native-config "$OUT/arm.yaml" --model-root "$BC_MODEL_ROOT" \
  --run-dir "$OUT/run" --work-root "$STATE" >"$OUT/session.log" 2>&1
PYTHONPATH="$lab/../.." python3 "$lab/eng22_baseline.py" --draft-metrics --model "$model" \
  --url "http://127.0.0.1:$port" --arm "$arm" --seeds 7 41 101 --tokens 256 --output "$OUT/rounds.jsonl"
