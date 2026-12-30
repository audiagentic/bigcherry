#!/usr/bin/env bash
# Card-free validation jobs inside the same ROCm image as the runtime build.
set -euxo pipefail

git config --global --add safe.directory /src
git config --global --add safe.directory /src/work/upstream/radiance.git
export RADIANCE_HOST_CC=gcc-14 RADIANCE_HOST_CXX=g++-14 PYTHONPATH=tools
export CCACHE_DIR=/src/work/.ccache CCACHE_BASEDIR=/src CCACHE_NOHASHDIR=true CCACHE_COMPILERCHECK=content
export CMAKE_BUILD_PARALLEL_LEVEL
CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
mkdir -p work/upstream "$CCACHE_DIR"
ccache --zero-stats
trap 'ccache --show-stats' EXIT

pin=$(sed -n 's/^pinned = "\(.*\)"/\1/p' engines/radiance/recipes.toml | head -1)
upstream=https://git.stilldeadco.de/audiagentic/bigcherry-radiance
mirror=https://github.com/audiagentic/bigcherry-radiance.git
if [ -d work/upstream/radiance.git ]; then
    git -C work/upstream/radiance.git worktree prune
    git -C work/upstream/radiance.git remote set-url origin "$upstream"
    git -C work/upstream/radiance.git cat-file -e "$pin^{commit}" 2>/dev/null \
        || git -C work/upstream/radiance.git fetch --prune origin '+refs/*:refs/*' \
        || git -C work/upstream/radiance.git fetch --prune "$mirror" '+refs/*:refs/*'
else
    git clone --bare "$upstream" work/upstream/radiance.git \
        || git clone --bare "$mirror" work/upstream/radiance.git
fi

case "$VALIDATION" in
    host-scheduler)
        BC_LANE_STAGE=source python3 -m bigcherry build --lane "$BUILD_LANE"
        readarray -t identity < <(python3 -c 'import json; d = json.load(open("work/lane-stage/source.done")); print(d["source"]); print(d["source_slice_id"])')
        status=0
        python3 tools/lab/radiance/scheduler_burst.py --source "${identity[0]}" \
            --expected-slice "${identity[1]}" --component-repo /src \
            --output /tmp/host-scheduler --jobs "$CMAKE_BUILD_PARALLEL_LEVEL" || status=$?
        if [ -d /tmp/host-scheduler ]; then
            mkdir -p work/validation-logs
            find /tmp/host-scheduler -maxdepth 1 -type f \( -name '*.log' -o -name '*.json' \) \
                -exec install -m 0644 -t work/validation-logs {} +
        fi
        if [ "$status" -ne 0 ]; then
            tail -n 60 work/validation-logs/*.log || true
            exit "$status"
        fi
        # Keep the recently used host objects without saving the restored HIP cache again.
        CCACHE_MAXSIZE=256M ccache --cleanup
        rm -rf "$CCACHE_DIR/tmp"
        ;;
    patch-compose)
        mkdir -p vendor
        git clone -q --shared --no-checkout work/upstream/radiance.git vendor/radiance
        git -C vendor/radiance checkout -q --detach "$pin"
        python3 -m bigcherry --engine radiance patch-compose-check --require-compile --jobs "$CMAKE_BUILD_PARALLEL_LEVEL"
        ;;
    serving-session)
        BC_LANE_STAGE=component:serving python3 -m bigcherry build --lane "$BUILD_LANE"
        plan=$(cat work/lane-stage/component_serving.done)
        [[ "$plan" =~ ^[a-f0-9]+$ ]]
        builds=(work/builds/*/"$plan")
        [ "${#builds[@]}" -eq 1 ]
        [ -d "${builds[0]}" ]
        status=0
        python3 -m bigcherry --engine radiance component-tests --build "${builds[0]}" --suite session || status=$?
        log="${builds[0]}/components/serving/ctest-component-tests.log"
        if [ -f "$log" ]; then
            install -Dm 0644 "$log" work/validation-logs/serving-session.log
        fi
        exit "$status"
        ;;
    *)
        echo "Unknown validation job: $VALIDATION" >&2
        exit 2
        ;;
esac
