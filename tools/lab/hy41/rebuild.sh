#!/usr/bin/env bash
# Rebuild this trial from a BC lane source, its SDK and a matching reference bundle.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "usage: $0 COMPOSED_SOURCE RUNTIME_PREFIX REFERENCE_BUNDLE NEW_OUTPUT" >&2
  exit 2
fi
: "${ROCM_PATH:?Set ROCM_PATH to the SDK used by the composed runtime}"
export CXX="${CXX:-c++}"
targets="gfx1100;gfx1201;gfx1030"
lab=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
sdk=$(realpath "$2")
base=$(realpath "$3")
out=$(realpath -m "$4")
if ! grep -Fq 'rad_kv_group_row_elems(&d)' "$src/core/runtime/kvbind.cpp"; then
  echo "expected the BC-composed rad0056 KV row width fix" >&2
  exit 1
fi
mkdir "$out"
cd "$out"
cp -R "$src" src
cp -R "$lab/../../../engines/radiance/"{components,shim,rewrite} .
cp "$lab/../../../engines/radiance/"{archs,calibration,helper_profile}.yaml .
chmod -R u+w src components
cp "$lab"/fourth{,_order}.h "$lab/hy41_split.h" src/core/
cp "$lab"/{attention,locked_profile,hy41_split,fourth,model_directory}.h components/serving/
cp "$lab/helper_w4.hip" components/libr3d-bc/
(cd src && git apply "$lab"/{placement,fp8,occupancy,shared_pool,window_pool}.patch)
cp "$lab/verify/price.h" src/core/sched/
(cd src && git apply "$lab"/verify/{prefix,short}.patch)
(cd components && git apply -p4 "$lab/host_pool.patch" &&
  git apply "$lab"/{locked,native_prompt,decode}.patch)

git apply "$lab/exchange.patch"
cp "$lab/broadcast.h" components/kernel-shared/exchange/
cp "$lab"/{broadcast_check,window_pool_check}.cpp src/core/

# Remap diagnostics, assertions and HIP compiler source locations.
maps="-ffile-prefix-map=$PWD=. -ffile-prefix-map=$lab=lab -ffile-prefix-map=$ROCM_PATH=rocm"
export CXXFLAGS="${CXXFLAGS:-} $maps" CFLAGS="${CFLAGS:-} $maps" HIPFLAGS="${HIPFLAGS:-} $maps"
cmake -G Ninja -S src -B engine -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS="$targets" \
  -DCMAKE_PROJECT_radiance_INCLUDE="$PWD/components/moe-remote/native_build.cmake" \
  -DRAD_HIP_RUNTIME="$ROCM_PATH/lib/libamdhip64.so" -DRAD_BUILD_TESTS=OFF -DRAD_WITH_FFMPEG=ON \
  -DBC_KV_CACHE_CMAKE="$PWD/components/kv-cache/CMakeLists.txt" \
  -DBC_RECORDER_CMAKE="$PWD/components/recorder/CMakeLists.txt" \
  -DBC_SCHEDULING_CMAKE="$PWD/components/scheduling/CMakeLists.txt" \
  -DBC_SERVING_V2_CMAKE="$PWD/components/serving/bc_serving_v2.cmake"
cmake --build engine -j6 --target radiance libr3d check-broadcast check-window-pool
# Link the test with the same AQL and rendezvous entry points as the engine.
# A plain HIP driver may fail before the kernel is dispatched on a mixed fleet.
for exe in radiance check-broadcast; do
  nm -D --defined-only "engine/bin/$exe" >"engine/$exe.exports"
  for symbol in __hipRegisterFatBinary __hipRegisterFunction hipLaunchKernel rad_bc_rendezvous_owner rad_bc_shared_slot; do
    grep -q " T $symbol\$" "engine/$exe.exports" || { echo "missing $symbol in $exe" >&2; exit 1; }
  done
done
cmake -G Ninja -S components/libexchange -B exchange -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$sdk" -DRADIANCE_SRC="$PWD/src" -DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1201" \
  -DRAD_HIP_RUNTIME="$ROCM_PATH/lib/libamdhip64.so" -DBUILD_TESTING=OFF
cmake --build exchange -j6 --target libexchange libexchange_gfx11
cmake -G Ninja -S components/libr3d-bc -B r3 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$sdk" -DRADIANCE_SRC="$PWD/src" -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DRAD_HIP_RUNTIME="$ROCM_PATH/lib/libamdhip64.so" -DBUILD_TESTING=OFF
cmake --build r3 -j6 --target libr3d-bc
cmake -G Ninja -S components/serving -B front -DCMAKE_PREFIX_PATH="$sdk" \
  -DRADIANCE_SRC="$PWD/src" -DRAD_HIPCC="$(command -v hipcc)" \
  -DRAD_HIP_RUNTIME="$ROCM_PATH/lib/libamdhip64.so" \
  -DRAD_HSA_RUNTIME="$ROCM_PATH/lib/libhsa-runtime64.so"
cmake --build front -j6 --target bc-serve
python3 "$lab/build.py" src plugin
"$CXX" -O3 -std=c++20 -fopenmp -Isrc/abi "$lab/engram.cpp" -o engram
mkdir -p dev/bin config
# The native front checks the SDK before it inspects a layout. Publish the
# SDK used here, without copying the reference build's binary identity.
python3 - "$base" "$ROCM_PATH" "$(command -v hipcc)" <<'PY'
import json
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[2]).resolve(strict=True)
if Path(sys.argv[3]).resolve(strict=True) != (root / "bin/hipcc").resolve(strict=True):
    raise ValueError("hipcc and the requested ROCm SDK disagree")
name = "bigcherry-build-metadata-radiance.json"
source = Path(sys.argv[1]) / name
if source.is_file():
    recorded = dict(json.loads(source.read_text())["toolchain"])["rocm_root"]
    if root != Path(recorded).resolve(strict=True):
        raise ValueError("reference bundle and build ROCm SDK disagree")
receipt = {"kind": "hy41-private", "toolchain": [["rocm_root", str(root)]]}
(Path("dev") / name).write_text(json.dumps(receipt) + "\n")
# The engine executes all expert work. Only the host library is
# needed by the stock plugin, never the standalone worker.
shutil.copytree(Path(sys.argv[1]) / "radiance_home", "dev/radiance_home",
                symlinks=True, ignore=shutil.ignore_patterns("r3_moe_worker"))
PY
# Releases put data beside the runtime home. Local lane builds keep
# the same payload in the home itself.
if [[ -d $base/data ]]; then
  cp -R "$base/data/." dev/data/
else
  cp -R "$base/radiance_home/data/." dev/data/
fi
chmod -R u+w dev/data
home=dev/radiance_home
chmod -R u+w "$home"
# A build prefix may carry a directory here. Keep that copy outside
# the assembled home and select the patched data files in both cases.
if [[ -d $home/data && ! -L $home/data ]]; then mv "$home/data" reference-data; fi
ln -sfnT ../data "$home/data"
install engine/bin/radiance dev/bin/
cp archs.yaml dev/data/
install r3/radiance_home/kernels/libr3d-bc.so "$home/kernels/"
install exchange/radiance_home/kernels/{libexchange,libexchange_gfx11}.so "$home/kernels/"
install front/bin/bc-serve "$home/bin/"
install engine/radiance_home/kernels/libr3d.so plugin/libhy41_gfx11.so "$home/kernels/"
install plugin/hyv4flash.so "$home/architectures/"
cp "$lab"/{serve.sh,retrieve.py} .
flags=("-ffile-prefix-map=$lab=lab" "-ffile-prefix-map=$PWD=." "-ffile-prefix-map=$ROCM_PATH=rocm" -O3 -std=c++17 -pthread --offload-arch=gfx1100 --offload-arch=gfx1201 --offload-arch=gfx1030
     -Isrc/abi -Isrc/libr4d -Isrc/libgeneric -Isrc/kernelcommon -Isrc/libquant)
hipcc "${flags[@]}" -fPIC -shared "$lab/fourth.hip" -o "$home/kernels/libhyfour.so"
hipcc "${flags[@]}" "$lab/fourth_check.hip" -o fourth_check
hipcc -O3 -std=c++17 --offload-arch=gfx1100 -Isrc/abi -Isrc/libr4d -Isrc/libgeneric \
  -Isrc/kernelcommon -Isrc/libquant "$lab/helper_check.hip" -o check-decode
# The standalone reader bypasses the engine loader. Compare its
# packing against this SDK before sealing the executable inventory.
"$CXX" -O2 -ffunction-sections -fdata-sections -std=c++17 -Wl,--gc-sections \
  -Isrc/abi -Isrc/libr4d -Isrc/kernelcommon -I"$ROCM_PATH/include" \
  "$lab/fourth_weights_test.cpp" -L"$home/kernels" -Wl,-rpath,'$ORIGIN/dev/radiance_home/kernels' \
  -lr4d -o check-weights
./check-weights
python3 "$lab/portable.py" dev
cp "$lab/target.json" dev/experts.json
cp "$lab/hy41-shared.yaml" config/
