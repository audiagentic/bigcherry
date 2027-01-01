#!/usr/bin/env bash
# Run inside a four-card lease. The lab prefix stays separate from installed releases.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
export RADIANCE_HOME="$root/dev/radiance_home"
[[ $# == 0 ]] || { echo "Configure config/hy41-shared.yaml before launch" >&2; exit 2; }
mkdir -p "$root/runs"
run=$(mktemp -d "$root/runs/session.XXXXXXXX")
echo "HY01 session in $run"
exec "$RADIANCE_HOME/bin/bc-serve" serve hy41-shared \
  --configs "$root/config" --model-root "$root" --work-root "$root/work" \
  --run-dir "$run" --engine-binary "$root/dev/bin/radiance"
