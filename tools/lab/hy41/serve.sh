#!/usr/bin/env bash
# Run inside a three- or four-card lease. The lab prefix stays separate from installed releases.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
export RADIANCE_HOME="$root/dev/radiance_home"
test -s "$root/hy41-ram.rad" || { echo "Missing hy41-ram.rad in $root" >&2; exit 1; }
mkdir -p "$root/runs"
run=$(mktemp -d "$root/runs/session.XXXXXXXX")
echo "HY01 session in $run"
if [[ -f "$root/config/hy41-shared.yaml" ]]; then
  [[ ${1:-hy41-shared} == hy41-shared ]] || exit 2
  if grep -q '^  helpers:' "$root/config/hy41-shared.yaml"; then
    test -s "$root/heat/trained.bin" || { echo "Missing cold helper priorities" >&2; exit 1; }
  fi
  set -- hy41-shared
elif [[ -f "$root/config/hy41-owner.yaml" ]]; then
  [[ ${1:-hy41-owner} == hy41-owner ]] || exit 2
  test -s "$root/heat/trained.bin" || { echo "Missing trained heat file" >&2; exit 1; }
  set -- hy41-owner
fi
layout=${1:-hy41-tp3}
case "$layout" in
  hy41-tp3|hy41-helpers|hy41-1m-512|hy41-owner|hy41-shared) ;;
  *) echo "Choose a layout in the trial config folder" >&2; exit 2 ;;
esac
exec "$RADIANCE_HOME/bin/bc-serve" serve "$layout" \
  --configs "$root/config" --model-root "$root" --work-root "$root/work" \
  --run-dir "$run" --engine-binary "$root/dev/bin/radiance"
