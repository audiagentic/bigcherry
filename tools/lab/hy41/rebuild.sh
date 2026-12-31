#!/usr/bin/env bash
# Rebuild this trial from a BC lane source, its SDK and a matching reference bundle.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "usage: $0 COMPOSED_SOURCE RUNTIME_PREFIX REFERENCE_BUNDLE NEW_OUTPUT" >&2
  exit 2
fi
owner=${HY41_OWNER:-0}
plugin_args=()
case "$owner" in
  0) ;;
  172|192|204) plugin_args+=(--owner "$owner") ;;
  *) echo "HY41_OWNER must be 0, 172, 192 or 204" >&2; exit 2 ;;
esac
if [[ ${HY41_OVERLAP:-0} == 1 ]]; then
  [[ $owner != 0 ]] || { echo "HY41_OVERLAP requires HY41_OWNER" >&2; exit 2; }
  plugin_args+=(--overlap)
fi
donor=${HY41_DONOR_MIB:-0}
hold=${HY41_HOLD_KV:-0}
case "$donor/$hold" in
  0/0) ;;
  512/[01]|1536/[01])
    if [[ $owner != 172 && $owner != 192 ]] || [[ ${HY41_OVERLAP:-0} == 1 ]]; then
      echo "The donor experiment requires HY41_OWNER=172 or 192 without helper overlap" >&2
      exit 2
    fi ;;
  *) echo "Use HY41_DONOR_MIB=512 or 1536 with optional HY41_HOLD_KV=1" >&2; exit 2 ;;
esac
lab=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
sdk=$(realpath "$2")
base=$(realpath "$3")
out=$(realpath -m "$4")
grep -q 'rad_kv_group_row_elems(&d)' "$src/core/runtime/kvbind.cpp" || {
  echo "Compose the source with the HY01 rad0056 row-width fix first" >&2
  exit 1
}
mkdir "$out"
cd "$out"
cp -R "$src" src
cp -R "$lab/../../../engines/radiance/"{components,shim,rewrite} .
cp "$lab/../../../engines/radiance/"{archs,calibration,helper_profile}.yaml .
chmod -R u+w src components
(cd src && git apply "$lab/surplus.patch" "$lab/fp8.patch" "$lab/cache_fixture.patch")
if [[ $donor != 0 ]]; then
  echo "target_compile_definitions(rad_core PRIVATE HY41_DONOR_MIB=$donor)" >>src/core/CMakeLists.txt
  if [[ $hold == 1 ]]; then (cd src && git apply "$lab/hold_kv.patch"); fi
fi
(cd components && git apply -p4 "$lab/host_pool.patch")
git apply "$lab/helper.patch"
if [[ ${HY41_PROFILE_HELPERS:-0} == 1 ]]; then git apply "$lab/helper_profile.patch"; fi
if [[ ${HY41_PROFILE_PASSES:-0} == 1 ]]; then (cd src && git apply "$lab/pass_profile.patch"); fi
export CXX="${CXX:-g++-14}"
cmake -G Ninja -S src -B engine -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS="gfx1100;gfx1201" \
  -DCMAKE_PROJECT_radiance_INCLUDE="$PWD/components/moe-remote/native_build.cmake" \
  -DRAD_HIP_RUNTIME="$ROCM_PATH/lib/libamdhip64.so" -DRAD_BUILD_TESTS=OFF -DRAD_WITH_FFMPEG=ON \
  -DBC_KV_CACHE_CMAKE="$PWD/components/kv-cache/CMakeLists.txt" \
  -DBC_RECORDER_CMAKE="$PWD/components/recorder/CMakeLists.txt" \
  -DBC_SCHEDULING_CMAKE="$PWD/components/scheduling/CMakeLists.txt" \
  -DBC_SERVING_V2_CMAKE="$PWD/components/serving/bc_serving_v2.cmake"
cmake --build engine -j6 --target radiance libr3d rad-kbench r3_moe_worker
# Install an independent, shape-guarded one-token path into the lab plugins only.
for card in 2 3; do
  dir="components/libr${card}d-bc"
  arch=gfx1030
  rows=extra_rows.cpp
  if [[ $card == 3 ]]; then
    arch=gfx1100
    rows=moe/moe_helper_rows.cpp
    if [[ $owner != 0 ]]; then
      echo "target_compile_definitions(libr3d-bc PRIVATE HY41_LOCAL_EXPERTS=$owner)" >>"$dir/CMakeLists.txt"
    fi
  fi
  cp "$lab/helper_w4.hip" "$dir/"
  sed -i '/^namespace {/i extern "C" int hy_w4(const RadArgs*, RadStream);
          s/^     r4d_rad_moe_gemm_w4a8,/     hy_w4,/' "$dir/$rows"
  grep -q '^     hy_w4,' "$dir/$rows"
  echo "target_sources(libr${card}d-bc PRIVATE helper_w4.hip)" >>"$dir/CMakeLists.txt"
  cmake -G Ninja -S "$dir" -B "r$card" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$sdk" -DRADIANCE_SRC="$PWD/src" -DCMAKE_HIP_ARCHITECTURES="$arch" \
    -DRAD_HIP_RUNTIME="$ROCM_PATH/lib/libamdhip64.so" -DBUILD_TESTING=OFF
  cmake --build "r$card" -j6 --target "libr${card}d-bc"
done
cmake -G Ninja -S components/serving -B front -DCMAKE_PREFIX_PATH="$sdk" \
  -DRADIANCE_SRC="$PWD/src" -DRAD_HIPCC="$(command -v hipcc)" \
  -DRAD_HIP_RUNTIME="$ROCM_PATH/lib/libamdhip64.so" \
  -DRAD_HSA_RUNTIME="$ROCM_PATH/lib/libhsa-runtime64.so"
cmake --build front -j6 --target bc-serve
python3 "$lab/build.py" src plugin "${plugin_args[@]}"
"$CXX" -O3 -march=native -std=c++20 -fopenmp -Isrc/abi "$lab/engram.cpp" -lcrypto -o engram
mkdir -p dev/bin config heat
cp -R "$base/radiance_home" "$base/data" dev/
home=dev/radiance_home
chmod -R u+w "$home"
ln -sfnT ../data "$home/data"
install engine/bin/radiance dev/bin/
cp archs.yaml dev/data/
install engine/radiance_home/helpers/r3_moe_worker "$home/helpers/"
install r2/radiance_home/kernels/libr2d-bc.so r3/radiance_home/kernels/libr3d-bc.so "$home/kernels/"
python3 "$lab/helper_seed.py" heat/cold.bin
if [[ $owner == 0 ]]; then
  cp "$lab/"{hy41-helpers,hy41-1m-512,hy41-tp3}.yaml config/
elif [[ $donor != 0 ]]; then
  cp "$lab/hy41-shared.yaml" config/
else
  cp "$lab/hy41-owner.yaml" config/
fi
install front/bin/bc-serve "$home/bin/"
install engine/radiance_home/kernels/libr3d.so plugin/libhy41_gfx11.so "$home/kernels/"
install plugin/hyv4flash.so "$home/architectures/"
cp "$lab"/{serve.sh,retrieve.py} .
