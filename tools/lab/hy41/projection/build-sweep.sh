#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
src=$(realpath "$1")
mkdir -p "$2"
cd "$2"
opts=(-ffp-contract=off -O3 -std=c++20 -fPIC -I. -I"$src"/{abi,kernelcommon,libr4d,libgeneric,libquant} -I"$src" -ffile-prefix-map="$src"=source --offload-arch=gfx1201)
hipcc "${opts[@]}" -c "$src/libr4d/r4d_gemm_fp8a8.hip" -o gemm.o
hipcc "${opts[@]}" -c "$src/libr4d/r4d_keyed.hip" -o keyed.o
c++ -std=c++20 -D__HIP_PLATFORM_AMD__ -O3 -I"$ROCM_PATH/include" "$here/sweep.cpp" gemm.o keyed.o -L"$ROCM_PATH/lib" -lamdhip64 -o sweep
