#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
src=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
for arch in gfx1100 gfx1201; do
    "${ROCM_PATH:?}"/bin/hipcc -std=c++17 -O3 -ffp-contract=off --offload-arch="$arch" \
        --no-offload-compress -fPIC -shared -I"$src/abi" -I"$src/kernelcommon" \
        -I"$src/libgeneric" junction.hip -o "$out/junction-$arch.so"
done
