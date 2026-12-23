#!/usr/bin/env bash
# Build and run the parked route-completeness checks (host only, no GPU).
# Usage: run.sh OUT_DIR   (a scratch directory that allows execution)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
component=$here/../../../../engines/radiance/components/moe-remote
shared=$component/../kernel-shared
out=${1:?usage: run.sh OUT_DIR}
mkdir -p "$out"
for t in f3_route_expected_test f3_native_route_seam_test route_sidecar_test route_sidecar_evaluate_test; do
    "${CXX:-g++}" -std=c++17 -I "$here" -I "$component" -I "$shared/mailbox" -I "$shared/w4" -pthread "$here/$t.cpp" -o "$out/$t"
    "$out/$t"
    echo "ok $t"
done
