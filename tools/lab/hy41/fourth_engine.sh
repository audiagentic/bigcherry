#!/usr/bin/env bash
# Private lab engine launcher. The serving front admits the three TP
# devices. The experiment separately reserves a fourth device for experts.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# The front also invokes this binary with all cards hidden for its
# config inspector. Only the admitted engine and its sizing pass need HIP.
if [[ ${1:-} != --config || ${3:-} != --bc-admission-fd ]]; then
    exec "$here/pressure" "$@"
fi
source "$here/device_roles.sh"
export HY41_EXPERT_COUNTS="${HY41_EXPERT_COUNTS:-168,172,172}"
device_roles "$here/devices" append 3 1 || {
    echo 'HY01 invalid device roles or tensor group disagrees with admission' >&2
    exit 2
}
[[ -f $here/model && -f $here/heat ]]
if [[ -f $here/expert-count ]]; then
    read -r HY41_XTX_COLD < "$here/expert-count"
    [[ $HY41_XTX_COLD =~ ^(3[6-9]|4[0-6])$ ]] || exit 2
    export HY41_COLD_1="$HY41_XTX_COLD" HY41_COLD_2="$HY41_XTX_COLD"
    export HY41_OWNER_CAPACITY=$((112-2*HY41_XTX_COLD))
fi
read -r mode floor step scope initial < "$here/policy"
[[ $floor =~ ^([0-9]|[1-8][0-9]|9[0-6])$ && $step =~ ^[1-9][0-9]{0,3}$ ]]
unset HY41_PIN_OWNER HY41_INITIAL_LAYERS HY41_XTX_FIXED HY41_XTX_BANK HY41_XTX_PIN HY41_FOURTH_PAIR HY41_FOURTH_SPREAD HY41_FOURTH_SUM HY41_FOURTH_I8 HY41_FOURTH_GRAPH HY41_FOURTH_QUEUES
if [[ -n $initial ]]; then
    [[ $scope == pinned && $initial =~ ^([0-9]|[1-3][0-9]|4[01])$ ]] || exit 2
    export HY41_INITIAL_LAYERS="$initial"
fi
case "$mode" in
    fp8) ;;
    int8) export HY41_FOURTH_I8=1 ;;
    replay) export HY41_FOURTH_I8=1 HY41_FOURTH_GRAPH=1 ;;
    queue) export HY41_FOURTH_I8=1 HY41_FOURTH_QUEUES=1 ;;
    sync) export HY41_FOURTH_I8=1 HY41_FOURTH_QUEUES=1 HY41_FOURTH_PAIR=1 ;;
    split) export HY41_FOURTH_I8=1 HY41_FOURTH_QUEUES=2 ;;
    *) echo 'HY01 fourth expects fp8, int8, replay, queue, sync or split' >&2; exit 2 ;;
esac
# One policy line. Other modes are the original R9700-only controls.
if [[ $scope == resident ]]; then
    export HY41_PIN_OWNER=1 HY41_OWNER_HOT=80
    scope=fixed
fi
case "$scope" in
    "") ;;
    all|all+sum|xtx|pinned|fixed)
        [[ $mode == queue || $mode == sync || $mode == split ]] || exit 2
        limit=32
        export HY41_FOURTH_SPREAD=1
        case "$scope" in
            xtx|pinned|fixed) export HY41_XTX_BANK=1; limit=40 ;;
        esac
        ((floor <= limit)) || exit 2
        if [[ $scope != all ]]; then export HY41_FOURTH_SUM=1; fi
        if [[ $scope == pinned || $scope == fixed ]]; then export HY41_XTX_PIN=1; fi
        if [[ $scope == fixed ]]; then export HY41_XTX_FIXED=1; fi ;;
    *) echo 'Expected all, all+sum, xtx, pinned, fixed or resident' >&2; exit 2 ;;
esac
export HY41_FOURTH_MODEL="$here/model" HY41_FOURTH_HEAT="$here/heat"
export HY41_FOURTH_FLOOR="$floor" HY41_FOURTH_STEP="$step"
exec "$here/pressure" "$@"
