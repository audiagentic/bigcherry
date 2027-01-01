#!/usr/bin/env bash
# Rebuild this trial from a BC lane source, its SDK and a matching reference bundle.
set -euo pipefail
# Both fixed and movable expert placements have faulted in xtx_prompt.
# Refuse legacy requests before the locked preset clears the environment.
if [[ ${HY41_XTX_PROMPT:-0} != 0 ]]; then
  echo "HY41_XTX_PROMPT is disabled after GPU memory faults (ENG39)" >&2
  exit 2
fi
locked=0
pointer_watch=0
native_prefill=0
if [[ ${1:-} == --native || ${1:-} == --locked || ${1:-} == --locked-native || ${1:-} == --locked-trace ]]; then
  if [[ $1 == --locked-trace ]]; then pointer_watch=1; fi
  if [[ $1 == --native || $1 == --locked-native ]]; then native_prefill=1; fi
  [[ $# == 7 ]] || {
    echo "usage: $0 --native|--locked|--locked-native|--locked-trace MODEL HEAT COMPOSED_SOURCE RUNTIME_PREFIX REFERENCE_BUNDLE NEW_OUTPUT" >&2
    exit 2
  }
  # This preset is a separate native executable. Ambient experiments must
  # never leak into a qualification build.
  for key in "${!HY41_@}"; do unset "$key"; done
  locked=1
  HY41_FOURTH_MODEL=$2 HY41_FOURTH_HEAT=$3
  shift 3
fi
if [[ $# != 4 ]]; then
  echo "usage: $0 COMPOSED_SOURCE RUNTIME_PREFIX REFERENCE_BUNDLE NEW_OUTPUT" >&2
  exit 2
fi
# Keep the historical comparison switches out of the integrated build.
legacy_options() {
owner=${HY41_OWNER:-0}
plugin_args=()
case "$owner" in
  0) ;;
  164|172|184|192|204) plugin_args+=(--owner "$owner") ;;
  *) echo "HY41_OWNER must be 0, 164, 172, 184, 192 or 204" >&2; exit 2 ;;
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
    if [[ $owner != 164 && $owner != 172 && $owner != 184 && $owner != 192 ]] || [[ ${HY41_OVERLAP:-0} == 1 ]]; then
      echo "The donor experiment requires HY41_OWNER=164, 172, 184 or 192 without helper overlap" >&2
      exit 2
    fi ;;
  *) echo "Use HY41_DONOR_MIB=512 or 1536 with optional HY41_HOLD_KV=1" >&2; exit 2 ;;
esac
cut=${HY41_SWITCH_AT:-}
pair=${HY41_DRAFT_PAIR:-0}
projection=--draft-pair
if [[ ${HY41_DRAFT_RANKS:-} == 1 && $pair == 0 ]]; then
  pair=1
  projection=--draft-local
elif [[ -n ${HY41_DRAFT_RANKS:-} ]]; then
  echo "Use HY41_DRAFT_RANKS=1 for local projections or HY41_DRAFT_PAIR=1 for two ranks" >&2
  exit 2
fi
if [[ $pair == 1 ]]; then
  [[ ${HY41_DFLY:-0} == 1 && ( $owner == 164 || $owner == 172 || $owner == 184 || $owner == 192 ) ]] || {
    echo "Draft pair needs HY41_DFLY=1 and owner 164, 172, 184 or 192" >&2
    exit 2
  }
  plugin_args+=("$projection")
elif [[ $pair != 0 || $owner == 164 || $owner == 184 ]]; then
  echo "Use HY41_DRAFT_PAIR=0 or 1. Owner 164 or 184 requires the pair." >&2
  exit 2
fi
if [[ ${HY41_DFLY:-0} == 1 ]]; then
  if [[ ( $pair == 0 && $owner != 172 ) || $donor != 1536 || -n $cut || $hold != 0 || ( ${HY41_STAGE:-0} != 0 && -z ${HY41_FOURTH:-} ) ]]; then
    echo "DFly requires fixed ownership, donor 1536 and normal lending. Staging needs the fourth device." >&2
    exit 2
  fi
  plugin_args+=(--dfly)
fi
if [[ -n $cut ]]; then
  if [[ $owner != 172 || $donor == 0 || ! $cut =~ ^(0|[1-9][0-9]{0,6})$ ]] || ((cut > 1048576)); then
    echo "Use HY41_SWITCH_AT=0..1048576 with HY41_OWNER=172 and a bounded donor" >&2
    exit 2
  fi
  plugin_args+=(--switch-at "$cut")
fi
targets="gfx1100;gfx1201"
fourth=${HY41_FOURTH:-}
if [[ -n $fourth ]]; then
  [[ $fourth =~ ^(fp8|int8|replay|queue|split|sync)$ ]] || { echo "Unknown HY41_FOURTH mode" >&2; exit 2; }
  [[ $pair == 1 && $owner == 172 && ${HY41_OCCUPANCY:-0} == 0 ]] ||
    { echo "Fourth device requires the 172 draft pair build without a switch" >&2; exit 2; }
  model=$(realpath "${HY41_FOURTH_MODEL:?need the RAM conversion}")
  heat=$(realpath "${HY41_FOURTH_HEAT:?need the hot-first order}")
  [[ -f $model && -f $heat && $(stat -c %s "$heat") == 262144 ]]
  rows=${HY41_FOURTH_ROWS:-8}
  default_bank=36
  if [[ $rows == 1024 ]]; then
    [[ $fourth == queue ]] || { echo "Prompt execution needs HY41_FOURTH=queue" >&2; exit 2; }
    default_bank=39
  fi
  bank=${HY41_XTX_COLD:-$default_bank}
  [[ $bank =~ ^(3[6-9]|4[0-6])$ ]] || { echo "HY41_XTX_COLD must be 36 to 46" >&2; exit 2; }
  targets+=";gfx1030"
  [[ $rows == 8 || $rows == 24 || $rows == 1024 ]] || { echo "HY41_FOURTH_ROWS must be 8, 24 or 1024" >&2; exit 2; }
  plugin_args+=(--fourth --fourth-rows "$rows")
fi
if [[ ${HY41_OCCUPANCY:-0} == 1 ]]; then
  [[ -n $cut && $hold == 0 ]] || { echo "Occupancy needs a threshold and normal lending" >&2; exit 2; }
  plugin_args+=(--occupancy)
fi
stage=${HY41_STAGE:-0}
window=
case "$stage" in
  window3|window10) window=${stage#window}; stage=selective ;;
esac
if [[ $stage == selective && -z $fourth ]]; then
  echo "Selective staging needs the fourth-device build" >&2; exit 2
fi
[[ $stage == 0 || $stage == 1 || $stage == selective ]] || exit 2
if [[ ${HY41_STAGE_TIMING:-0} == 1 && ( $stage == 0 || -z $fourth ) ]]; then
  echo "Staging timing needs the fourth-device build with staging on" >&2; exit 2
fi
if [[ $stage != 0 && ($donor == 0 || $hold != 0) ]]; then
  echo "Staging requires a bounded donor and normal KV lending" >&2
  exit 2
fi
histogram=
if [[ -n ${HY41_COLD_LAYERS:-} && ( -z ${HY41_COLD_HISTOGRAM:-} || ! $HY41_COLD_LAYERS =~ ^([1-9]|[1-3][0-9]|4[01])$ ) ]]; then
  echo "Set the cold histogram and choose 1 to 41 preferred layers" >&2
  exit 2
fi
if [[ -n ${HY41_COLD_HISTOGRAM:-} ]]; then
  if [[ $owner != 172 || $donor != 1536 || -n $cut || $hold != 0 ||
        ${HY41_STAGE:-0} != 0 || ${HY41_DFLY:-0} != 0 ]]; then
    echo "Cold helper needs the direct-read, fixed 172 control with donor 1536" >&2
    exit 2
  fi
  histogram=$(realpath "$HY41_COLD_HISTOGRAM")
  [[ $(stat -c %s "$histogram") == 262144 ]] || { echo "Expected 65536 counts" >&2; exit 2; }
fi
if [[ ${HY41_PREFETCH:-0} == 1 ]]; then
  if [[ $owner != 172 || $donor != 1536 || -n $cut || -n $histogram || $hold != 0 ||
        ${HY41_STAGE:-0} != 0 || ( ${HY41_DFLY:-0} != 0 && -z $fourth ) ]]; then
    echo "Prefetch needs fixed 172 with donor 1536, no staging, and no separate drafter" >&2
    exit 2
  fi
  plugin_args+=(--prefetch)
fi
}

if ((locked)); then
  model=$(realpath "$HY41_FOURTH_MODEL")
  heat=$(realpath "$HY41_FOURTH_HEAT")
  targets="gfx1100;gfx1201;gfx1030"
  fourth=queue rows=1024 stage=0 cut= window= histogram= donor=0
  plugin_args=(--dfly --draft-pair --fourth --fourth-rows "$rows")
else
  legacy_options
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
if ((locked)); then
  python3 "$lab/lock_target.py" "$model" "$heat"
  mkdir -p config
  python3 "$lab/layout.py" prefill config --trial locked
fi
cp -R "$src" src
cp -R "$lab/../../../engines/radiance/"{components,shim,rewrite} .
cp "$lab/../../../engines/radiance/"{archs,calibration,helper_profile}.yaml .
chmod -R u+w src components
(cd src && git apply "$lab/surplus.patch" "$lab/fp8.patch" "$lab/cache_fixture.patch")
if [[ -n $fourth ]]; then
  cp "$lab"/fourth{,_order}.h "$lab/hy41_split.h" src/core/
  (cd src && git apply "$lab/xtx.patch")
fi
if [[ ${HY41_PREFETCH:-0} == 1 ]]; then
  (cd src && git apply --include=core/engine_bringup.cpp "$lab/prefetch.patch")
fi
if [[ -n $histogram ]]; then (cd src && git apply "$lab/cold_pool.patch"); fi
if [[ ${HY41_OCCUPANCY:-0} == 1 || -n $fourth ]]; then (cd src && git apply "$lab/occupancy.patch"); fi
if [[ $stage != 0 ]]; then (cd src && git apply "$lab/stage.patch"); fi
if [[ $stage == selective ]]; then (cd src && git apply "$lab/selective.patch"); fi
if [[ -n $window ]]; then
  (cd src && git apply "$lab/window.patch")
  echo "target_compile_definitions(rad_core PRIVATE HY41_WINDOW=$window)" >>src/core/CMakeLists.txt
fi
if [[ ${HY41_STAGE_TIMING:-0} == 1 ]]; then (cd src && git apply "$lab/stage_timing.patch"); fi
if [[ $donor != 0 ]]; then
  echo "target_compile_definitions(rad_core PRIVATE HY41_DONOR_MIB=$donor)" >>src/core/CMakeLists.txt
  if [[ $hold == 1 ]]; then (cd src && git apply "$lab/hold_kv.patch"); fi
fi
(cd components && git apply -p4 "$lab/host_pool.patch")
if ((locked)); then
  cp "$lab/locked_profile.h" "$lab/hy41_split.h" "$lab/fourth.h" components/serving/
  (cd src && git apply "$lab/shared_pool.patch")
  (cd components && git apply "$lab/locked.patch")
  if ((pointer_watch)); then
    (cd src && git apply "$lab/pointer_watch.patch")
    cp "$lab/pointer_watch.inc" src/core/runtime/
  fi
  if ((native_prefill)); then
    (cd components && git apply "$lab/native_prompt.patch")
  fi
fi
git apply "$lab/helper.patch"
if [[ ${HY41_PROFILE_HELPERS:-0} == 1 ]]; then git apply "$lab/helper_profile.patch"; fi
if [[ ${HY41_PROFILE_PASSES:-0} == 1 ]]; then (cd src && git apply "$lab/pass_profile.patch"); fi
export CXX="${CXX:-g++-14}"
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
cmake --build engine -j6 --target radiance libr3d rad-kbench r3_moe_worker
# Install an independent, shape-guarded one-token path into the lab plugins only.
for card in 2 3; do
  dir="components/libr${card}d-bc"
  arch=gfx1030
  rows_file=extra_rows.cpp
  if [[ $card == 3 ]]; then
    arch=gfx1100
    rows_file=moe/moe_helper_rows.cpp
    if [[ -n $cut ]]; then
      cat >>"$dir/CMakeLists.txt" <<'CMAKE'
target_sources(libr3d-bc PRIVATE helper_w4_secondary.hip)
set_source_files_properties(helper_w4.hip PROPERTIES COMPILE_DEFINITIONS "HY41_DUAL;HY41_LOCAL_EXPERTS=192")
set_source_files_properties(helper_w4_secondary.hip PROPERTIES COMPILE_DEFINITIONS "hy_w4=hy_w4_212;HY41_LOCAL_EXPERTS=212")
CMAKE
      cp "$lab/helper_w4.hip" "$dir/helper_w4_secondary.hip"
    elif [[ -n $fourth ]]; then
      echo "target_compile_definitions(libr3d-bc PRIVATE HY41_RUNTIME_WIDTH)" >>"$dir/CMakeLists.txt"
    elif [[ $owner != 0 ]]; then
      echo "target_compile_definitions(libr3d-bc PRIVATE HY41_LOCAL_EXPERTS=$owner)" >>"$dir/CMakeLists.txt"
    fi
  fi
  cp "$lab/helper_w4.hip" "$dir/"
  sed -i '/^namespace {/i extern "C" int hy_w4(const RadArgs*, RadStream);
          s/^     r4d_rad_moe_gemm_w4a8,/     hy_w4,/' "$dir/$rows_file"
  grep -q '^     hy_w4,' "$dir/$rows_file"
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
"$CXX" -O3 -std=c++20 -fopenmp -Isrc/abi "$lab/engram.cpp" -lcrypto -o engram
mkdir -p dev/bin config heat
# The native front checks the SDK before it inspects a layout. Publish the
# SDK used here, without copying the reference build's binary identity.
python3 - "$base" "$ROCM_PATH" "$(command -v hipcc)" <<'PY'
import json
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
PY
cp -R "$base/radiance_home" dev/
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
install engine/radiance_home/helpers/r3_moe_worker "$home/helpers/"
install r2/radiance_home/kernels/libr2d-bc.so r3/radiance_home/kernels/libr3d-bc.so "$home/kernels/"
python3 "$lab/helper_seed.py" heat/cold.bin
role=shared
if ((locked)); then
  role=prefill
elif [[ $owner == 0 ]]; then
  role=controls
elif [[ $donor == 0 ]]; then
  role=owner
elif [[ -n $fourth ]]; then
  role=engine
  if [[ $rows == 1024 ]]; then role=prefill; fi
elif [[ -n $histogram ]]; then
  role=cold
  python3 "$lab/owner_seed.py" "$histogram" heat/trained.bin --layers "${HY41_COLD_LAYERS:-41}" --engine-units "${HY41_COLD_ENGINE_UNITS:-0}"
elif [[ ${HY41_DFLY:-0} == 1 ]]; then
  role=draft
elif [[ -n $cut ]]; then
  role=switch
  for arch in gfx1100 gfx1201; do
    name=libhyroute_$arch
    hipcc -O3 -std=c++17 -DHY_NAME=\"$name\" -DHY_ARCH=\"$arch\" --offload-arch="$arch" \
      -Isrc/libr4d -Isrc/kernelcommon -Isrc/abi -Isrc/libquant -fPIC -shared \
      "$lab/route.hip" -o "$home/kernels/$name.so"
  done
fi
if ((!locked)); then python3 "$lab/layout.py" "$role" config; fi
install front/bin/bc-serve "$home/bin/"
install engine/radiance_home/kernels/libr3d.so plugin/libhy41_gfx11.so "$home/kernels/"
install plugin/hyv4flash.so "$home/architectures/"
cp "$lab"/{serve.sh,retrieve.py} .
if [[ -n $fourth ]]; then
  flags=("-ffile-prefix-map=$lab=lab" "-ffile-prefix-map=$PWD=." "-ffile-prefix-map=$ROCM_PATH=rocm" -O3 -std=c++17 -pthread -DHY41_FOURTH_ROWS="$rows" --offload-arch=gfx1100 --offload-arch=gfx1201 --offload-arch=gfx1030
         -Isrc/abi -Isrc/libr4d -Isrc/libgeneric -Isrc/kernelcommon -Isrc/libquant)
  hipcc "${flags[@]}" -fPIC -shared "$lab/fourth.hip" -lcrypto -o "$home/kernels/libhyfour.so"
  hipcc "${flags[@]}" "$lab/fourth_check.hip" -lcrypto -o fourth_check
  ln -s "$model" hy41-ram.rad
  ln -s ../../hy41-ram.rad dev/bin/model
  ln -s "$heat" dev/bin/heat
  if ((locked)); then
    cp "$lab/target.json" dev/experts.json
    # The standalone reader bypasses the engine loader. Compare its
    # packing against this SDK before sealing the executable inventory.
    "$CXX" -O2 -ffunction-sections -fdata-sections -std=c++17 -Wl,--gc-sections \
      -Isrc/abi -Isrc/libr4d -Isrc/kernelcommon -I"$ROCM_PATH/include" \
      "$lab/fourth_weights_test.cpp" -L"$home/kernels" -Wl,-rpath,'$ORIGIN/dev/radiance_home/kernels' \
      -lr4d -o check-weights
    ./check-weights
    python3 "$lab/portable.py" dev
    # No shell between bc-serve and the engine. Bind the binary and
    # plugin inventory for offline verification before each trial.
    (cd dev && find bin radiance_home -type f -print0 | LC_ALL=C sort -z |
      xargs -0 sha256sum) > runtime.sha256
    exit 0
  fi
  mv dev/bin/radiance dev/bin/pressure
  echo "$bank" >dev/bin/expert-count
  install "$lab/fourth_engine.sh" dev/bin/radiance
  install -m 644 "$lab/../integrated/device_roles.sh" dev/bin/
  if [[ ${HY41_STAGE_TIMING:-0} == 1 ]]; then
    # Event timestamps require queue profiling from engine startup.
    sed -i '2i export RADIANCE_AQL_PROFILE=1' dev/bin/radiance
  fi
  if [[ $rows == 1024 ]]; then
    scope=pinned
    echo "queue $((bank > 44 ? 112 - 2 * bank : 24)) 96 $scope" >dev/bin/policy
  else
    echo "$fourth 8 96" >dev/bin/policy
  fi
fi
