#!/usr/bin/env bash
# Run inside a three- or four-card lease. The lab prefix stays separate from installed releases.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
export RADIANCE_HOME="$root/dev/radiance_home"
test -s "$root/hy41-ram.rad" || { echo "Missing hy41-ram.rad in $root" >&2; exit 1; }
mkdir -p "$root/runs"
run=$(mktemp -d "$root/runs/session.XXXXXXXX")
echo "HY01 session in $run"
layout=${1:-hy41-tp3}
case "$layout" in
  hy41-tp3|hy41-helpers|hy41-1m-512) ;;
  *) echo "Choose hy41-tp3, hy41-helpers or hy41-1m-512" >&2; exit 2 ;;
esac
exec "$RADIANCE_HOME/bin/bc-serve" serve "$layout" \
  --configs "$root/config" --model-root "$root" --work-root "$root/work" \
  --run-dir "$run" --engine-binary "$root/dev/bin/radiance"
