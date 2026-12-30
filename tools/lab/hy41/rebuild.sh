#!/usr/bin/env bash
# Rebuild this trial from a BC lane source, its SDK and a matching reference bundle.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "usage: $0 COMPOSED_SOURCE RUNTIME_PREFIX REFERENCE_BUNDLE NEW_OUTPUT" >&2
  exit 2
fi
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
cp -R "$lab/../../../engines/radiance/components" components
cp "$lab/../../../engines/radiance/"{archs,calibration,helper_profile}.yaml .
chmod -R u+w src components
(cd src && git apply "$lab/surplus.patch" "$lab/fp8.patch" "$lab/cache_fixture.patch")
(cd components && git apply -p4 "$lab/host_pool.patch")
export CXX="${CXX:-g++-14}"
cmake -G Ninja -S src -B engine -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS="gfx1100;gfx1201" \
  -DRAD_BUILD_TESTS=OFF -DRAD_WITH_FFMPEG=ON \
  -DBC_KV_CACHE_CMAKE="$PWD/components/kv-cache/CMakeLists.txt" \
  -DBC_RECORDER_CMAKE="$PWD/components/recorder/CMakeLists.txt" \
  -DBC_SCHEDULING_CMAKE="$PWD/components/scheduling/CMakeLists.txt" \
  -DBC_SERVING_V2_CMAKE="$PWD/components/serving/bc_serving_v2.cmake"
cmake --build engine -j6 --target radiance libr3d rad-kbench
cmake -G Ninja -S components/serving -B front -DCMAKE_PREFIX_PATH="$sdk" \
  -DRADIANCE_SRC="$PWD/src" -DRAD_HIPCC="$(command -v hipcc)" \
  -DRAD_HIP_RUNTIME="$ROCM_PATH/lib/libamdhip64.so" \
  -DRAD_HSA_RUNTIME="$ROCM_PATH/lib/libhsa-runtime64.so"
cmake --build front -j6 --target bc-serve
python3 "$lab/build.py" src plugin
"$CXX" -O3 -march=native -std=c++20 -fopenmp -Isrc/abi "$lab/engram.cpp" -lcrypto -o engram
mkdir -p dev/bin config
cp -R "$base/radiance_home" "$base/data" dev/
home=dev/radiance_home
chmod -R u+w "$home"
ln -sfnT ../data "$home/data"
install engine/bin/radiance dev/bin/
install front/bin/bc-serve "$home/bin/"
install engine/radiance_home/kernels/libr3d.so plugin/libhy41_gfx11.so "$home/kernels/"
install plugin/hyv4flash.so "$home/architectures/"
cp "$lab"/{serve.sh,retrieve.py} .
cp "$lab/hy41-tp3.yaml" config/
