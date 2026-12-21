#!/usr/bin/env bash
# Private native KL only. Parent acquires the whole GPU lease.
set -euo pipefail
: "${BUILD:?}" "${RUN:?}"
case "$1" in
  trace|force|gdp|shared) ;;
  *) echo 'expected trace, force, gdp or shared' >&2; exit 2 ;;
esac
export BUILD RUN
exec agent-lease acquire gpu --ttl 25m --est 7m \
  --purpose "NCK13/14 private native KL $1" --wait -- bash -s -- "$1" <<'NCK_LEASED'
set -euo pipefail
ulimit -n 65536
mode=$1
stage=$mode
if [[ $mode == force ]]; then stage=trace; fi
export RADIANCE_HOME="$RUN/$stage/home"
cd "$RUN/jobs"
unset NCK_FORCE NCK_TRACE
sha256sum "$BUILD/bin/radiance" "$RADIANCE_HOME/architectures/mistrallarge5.so" \
  "$RADIANCE_HOME"/kernels/{libr3d-bc,libr4d,libr3moe}.so >"$mode.sha256"
case "$mode" in
  trace) keys=(record reference pair three) ;;
  force) keys=(forcedpair forcedthree); export NCK_FORCE="$PWD/reference" ;;
  *)
    # Keep independent serial references for the two prototype plugins.
    keys=(pair*-record.yaml pair*-self.yaml pair*-pipe.yaml pair*-tp1.yaml
          three*-record.yaml three*-self.yaml three*-pipe.yaml three*-tp1.yaml
          pair*-timeline.yaml three*-timeline.yaml)
    ;;
esac
for job in "${keys[@]}"; do
  key=${job%.yaml}
  [[ -f $key.yaml && ! -e $key.log ]] || { echo "missing or reused job $key" >&2; exit 1; }
  for attempt in {1..90}; do
    if rocm-smi --showmeminfo vram --showpids >"$key.gpu" &&
      awk '/Used Memory/ {n++; if ($NF>1073741824) busy=1} END {exit (n<4 || busy)}' "$key.gpu";then
      break
    fi
    sleep 2
  done
  [[ $attempt -lt 90 ]] || exit 1
  prefix=()
  if [[ $key == *timeline ]];then
    prefix=(rocprofv3 --kernel-trace --output-format csv --output-directory "$PWD/$key" --)
  elif [[ $stage == trace && $key != record ]]; then
    export NCK_TRACE="$PWD/$key"
  fi
  echo "$key"
  timeout -k 10 240 "${prefix[@]}" "$BUILD/bin/radiance" --config "$PWD/$key.yaml" >"$key.log" 2>&1
  if [[ $key == *pipe || $key == *tp1 || $key == *timeline ]]; then
    for rank in 0 1 2; do grep "NCK14 .* rank=$rank " "$key.log"; done
  fi
  if [[ $key != *record ]]; then
    jq -e '.all | select(.positions>0) | [.positions,.kld.mean,.kld.p99_9,.top1_agreement]' "$key.json"
  fi
done
NCK_LEASED
