#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
src=$(realpath "$1")
cd "$2"
echo '{global: rad_kernel_*; rad_plugin_*; local: *;};' >proj.map
c++ -std=c++20 -O3 -fPIC -ffunction-sections -fdata-sections -I"$src"/{abi,kernelcommon,libr4d,libgeneric,libquant} \
  -I"$src" -ffile-prefix-map="$src"=source -ffile-prefix-map="$here"=lab \
  -c "$here/rows.cpp" -o rows.o
hipcc -shared -Wl,--gc-sections,--no-undefined,--version-script=proj.map rows.o gemm.o keyed.o -o libhyproj.so
