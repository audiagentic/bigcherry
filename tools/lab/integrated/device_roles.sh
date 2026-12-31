# Validate a private lab device map against admission before HIP initialises.
# The file has one line with two CSV fields, tensor ranks then expert devices.
# "complete" checks an already combined admission. "append" is only for the
# private expert plugin on a separately reserved, whole-host GPU lease.
device_roles() {
    local file=$1 mode=$2 nt=$3 ne=$4 tensor expert extra id visible logical i
    local -a lines tp ep
    local -A seen=()
    mapfile -t lines < "$file" || return 2
    (( ${#lines[@]} == 1 )) || return 2
    read -r tensor expert extra <<< "${lines[0]}"
    [[ -z $extra && $tensor =~ ^[0-9]+(,[0-9]+)*$ && $expert =~ ^[0-9]+(,[0-9]+)*$ ]] || return 2
    IFS=, read -ra tp <<< "$tensor"
    IFS=, read -ra ep <<< "$expert"
    (( ${#tp[@]} == nt && ${#ep[@]} == ne )) || return 2
    for id in "${tp[@]}" "${ep[@]}"; do
        [[ $id =~ ^(0|[1-9][0-9]*)$ && -z ${seen[$id]+set} ]] || return 2
        seen[$id]=1
    done
    visible=$tensor
    logical=0
    for ((i=1; i<nt; i++)); do logical+=",$i"; done
    if [[ $mode == append ]]; then
        [[ ${ROCR_VISIBLE_DEVICES:-} == "$visible" && ${HIP_VISIBLE_DEVICES:-} == "$logical" ]] || return 2
    elif [[ $mode != complete ]]; then
        return 2
    fi
    visible+=",$expert"
    for ((; i<nt+ne; i++)); do logical+=",$i"; done
    if [[ $mode == complete ]]; then
        [[ ${ROCR_VISIBLE_DEVICES:-} == "$visible" && ${HIP_VISIBLE_DEVICES:-} == "$logical" ]] || return 2
    else
        export ROCR_VISIBLE_DEVICES="$visible" HIP_VISIBLE_DEVICES="$logical"
    fi
}
