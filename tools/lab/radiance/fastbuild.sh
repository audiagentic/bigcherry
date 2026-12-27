#!/bin/bash
# Incremental rebuild of the moe worker, the hand-off's host library and the libr3moe plugins inside an existing lane build (seconds, not the 25 minutes a fresh
# lane build takes). The moe-remote sub-build compiles straight from the checkout, so: check out the commit, ninja the two targets, copy
# the outputs into the build's radiance_home. Use it for the edit-test loop; the lane build (bigcherry build) stays the formal build.
# Usage: fastbuild.sh <commit> [BUILD_DIR]   (BUILD_DIR defaults to $FASTBUILD_DIR, then the newest build with a moe-remote sub-build)
set -euo pipefail
SHA=$1
CHECKOUT=${FASTBUILD_CHECKOUT:-${BC_WORK_ROOT}/wt-accept}
WORK=${WORK:-${BC_REPO_ROOT}/work}
B=${2:-${FASTBUILD_DIR:-$(ls -td $WORK/builds/*/*/ | while read d; do [ -f "${d}components/moe-remote/build.ninja" ] && { echo "${d%/}"; break; }; done)}}
source "$(dirname "${BASH_SOURCE[0]}")/lab-env.sh"; export PATH=$ROCM_PATH/bin:$PATH
git -C "$CHECKOUT" fetch -q origin 2>/dev/null || true
git -C "$CHECKOUT" checkout -q --detach "$SHA"
git -C "$CHECKOUT" log --oneline -1
LOG=$(mktemp)
if ! ninja -C "$B/components/moe-remote" r3_moe_worker bc_moe_host libr3moe libr3moe_gfx11 > "$LOG" 2>&1; then
  grep -E "error|FAILED" "$LOG" | head -8
  echo "FASTBUILD_FAILED"
  exit 1
fi
grep -E "^\[[0-9]+/[0-9]+\] (Linking|Building)" "$LOG" | tail -4
install -m 755 "$B/components/moe-remote/helpers/r3_moe_worker" "$B/radiance_home/helpers/r3_moe_worker"
install -m 755 "$B/components/moe-remote/radiance_home/helpers/libbc_moe_host.so" "$B/radiance_home/helpers/libbc_moe_host.so"
for lib in libr3moe libr3moe_gfx11; do install -m 755 "$B/components/moe-remote/radiance_home/kernels/$lib.so" "$B/radiance_home/kernels/$lib.so"; done
echo "FASTBUILD_OK $B"
