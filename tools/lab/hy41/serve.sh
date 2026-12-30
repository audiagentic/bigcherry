#!/usr/bin/env bash
# Run inside a three-card lease. The lab prefix stays separate from installed releases.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
export RADIANCE_HOME="$root/dev/radiance_home"
test -s "$root/hy41-ram.rad" || { echo "Missing hy41-ram.rad in $root" >&2; exit 1; }
mkdir -p "$root/runs"
run=$(mktemp -d "$root/runs/session.XXXXXXXX")
echo "HY01 session in $run"
exec "$RADIANCE_HOME/bin/bc-serve" serve hy41-tp3 \
  --configs "$root/config" --model-root "$root" --work-root "$root/work" \
  --run-dir "$run" --engine-binary "$root/dev/bin/radiance"
