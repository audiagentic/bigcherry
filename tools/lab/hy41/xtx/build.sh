#!/usr/bin/env bash
# Build scratch plugins only. Nothing in the installed runtime is replaced.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath -e "${1:?composed Radiance source tree}")
out=${2:?fresh output directory}
mkdir "$out"
cd "$out"
cp "$here"/{head_pair.h,small_bias.h,rows.cpp,check.cpp} .
python3 -B "$here/generate.py" "$src"
flags=(-ffp-contract=off -O3 -std=c++20 -fPIC -I. -I"$src"/{abi,kernelcommon,libr3d,libgeneric,libquant}
       -I"$src" "-ffile-prefix-map=$src=source" "-ffile-prefix-map=$PWD=lab")
echo '{global: rad_kernel_*; rad_plugin_*; local: *;};' >exports.map
for file in bias head; do
    hipcc "${flags[@]}" --offload-arch=gfx1100 -c "$file.hip" -o "$file.o"
done
for variant in head both; do
    options=(-DHEAD)
    if [[ $variant == both ]]; then options+=(-DBIAS); fi
    c++ "${flags[@]}" "${options[@]}" -c rows.cpp -o rows.o
    mkdir "$variant"
    hipcc -shared -Wl,--no-undefined,--version-script=exports.map rows.o bias.o head.o \
        -o "$variant/libhyfast_gfx11.so"
    patchelf --set-rpath "" "$variant/libhyfast_gfx11.so"
    patchelf --remove-rpath "$variant/libhyfast_gfx11.so"
done
hipcc -O2 -I"$src/abi" --offload-arch=gfx1100 check.cpp -ldl -o check
