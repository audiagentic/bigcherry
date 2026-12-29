#!/bin/bash
# Gate E for a published radiance release: install it into an isolated root, verify the root, then start, canary and
# stop the production layouts (flashnext-4gpu, qwen27b-tp3-long-q8, qwen4-tp2-xtx-iq8r, glimmer15-tp3-iq8r-bf16i8
# and nemochonk-tp3-xtx), one short GPU lease per start.
#
# Usage:
#   bash tools/lab/radiance/gate-e.sh TAG [--wait [--wait-timeout MIN]] [--from DIR] [--result FILE] [--keep] [--force]
#
#   TAG              the release tag, e.g. bc-radiance-2020.11.2 (or the bare version 2020.11.2)
#   --wait           poll the GitHub release until its three assets exist (archive, .sha256, .receipt.json); safe to run
#                    detached before the release is published. Without it, missing assets are an error.
#   --wait-timeout   minutes to wait for the assets (default 240; only with --wait)
#   --from DIR       take the three assets from DIR (packed by `release-bundle` from a local build) instead of the release
#   --result FILE    also append the one-line result to FILE (the only thing kept; keep it next to the evidence)
#   --keep           keep the temp directory and install root (the default; accepted for old callers' scripts)
#   --discard        delete the temp directory and install root at the end when the run passes (a failed run always keeps them)
#   --force          start the layouts even when this payload already passed (a changed driver, host or model store)
#
# The layouts and their heat files are those of this checkout's layouts/radiance (run it from main): a release carries none
# (RSC52). The result line names the layouts commit.
#
# A bundle whose runtime files and ROCm version equal those of the last recorded PASS, with the same layout list and layout
# files, is not started again: the line says SKIP and names that tag. The record is $GATE_E_STATE/last-pass, written only on PASS; the
# result line carries the payload digest.
#
# Each layout's start also leaves out-LAYOUT/host-load.txt: the load average and the busiest processes just before the start
# and again after the decode sample, so a slow start can be told from a busy host.
#
# Steps: wait for assets; download to a temp directory; check the archive's sha256; `bc-release install` into a fresh
# root with the ROCm SDK; `bc-release verify`; then per layout, under `agent-lease acquire gpu`, a native
# `bc-serve serve` of the layout at stock power (an arm copy of its YAML: a gate writes no power setting, and
# its fresh work root holds no qualifying receipt) with that fresh work root (so the start includes planning), seconds
# until state=running, a
# temperature-0 canary ("The capital of France is", eight tokens, the text must contain "Paris"), decode and prefill rate
# samples, the fixed load test in gate_e_load.py (every request must complete; its rates are recorded), and a clean stop (stop
# and serve exit codes 0).
#
# The start wait has no fixed cap: it ends when the layout is running or its serve process exits (a first start on a fresh work root measures).
#
# Output, one line to stdout (and to --result):
#   TAG | archive id (first 8) | flashnext-4gpu to running (s) | qwen27b-tp3-long-q8 to running (s) | PASS or FAIL: reasons
# the same columns as the Gate E evidence table. The last column also carries, in parentheses, the decode and prefill
# rates, each layout's load test line, and the Qwen4 and Glimmer layouts' start times. Exit 0 only if every check passed.
#
# Needs: gh (authenticated), agent-lease, curl, the ROCm SDK at $ROCM_PATH (default /opt/rocm-7.2.4) and the model
# store ($BC_MODEL_ROOT) with the layouts' models. It deletes only the temp directory it created.
# The layouts keep their measured plans in $GATE_E_STATE (default $BC_WORK_ROOT/gate-e-state, one directory a layout), so only
# the first run measures; delete that directory to force a measuring start.
# Each start serves on a free port: the first of $GATE_E_PORTS (LOW-HIGH) when the host limits them, else one the OS assigns.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

REPO=${GATE_E_REPO:-audiagentic/bigcherry}
LAYOUTS=(flashnext-4gpu qwen27b-tp3-long-q8 qwen4-tp2-xtx-iq8r glimmer15-tp3-iq8r-bf16i8 nemochonk-tp3-xtx)
TAG="" WAIT=0 WAIT_MIN=240 RESULT="" KEEP=1 FORCE=0

usage() {
  sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --wait) WAIT=1; shift ;;
    --from) [ $# -ge 2 ] || usage; FROM=$2; shift 2 ;;
    --wait-timeout) [ $# -ge 2 ] || usage; WAIT_MIN=$2; shift 2 ;;
    --result) [ $# -ge 2 ] || usage; RESULT=$2; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --force) FORCE=1; shift ;;
    --discard) KEEP=0; shift ;;
    -h|--help) usage ;;
    -*) echo "gate-e: unknown option: $1" >&2; usage ;;
    *) [ -z "$TAG" ] || usage; TAG=$1; shift ;;
  esac
done
[ -n "$TAG" ] || usage
case "$TAG" in bc-radiance-*) ;; *) TAG=bc-radiance-$TAG ;; esac
[[ "$WAIT_MIN" =~ ^[1-9][0-9]*$ ]] || { echo "gate-e: --wait-timeout must be a positive integer (minutes)" >&2; exit 2; }

source tools/env/bigcherry-env.sh >/dev/null 2>&1
: "${BC_WORK_ROOT:?gate-e: BC_WORK_ROOT is not set}"
: "${BC_MODEL_ROOT:?gate-e: BC_MODEL_ROOT is not set}"
export ROCM_PATH=${ROCM_PATH:-/opt/rocm-7.2.4}
export HIP_PATH=$ROCM_PATH
export LD_LIBRARY_PATH=/opt/ffmpeg6/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$ROCM_PATH/bin:$PATH

FAILS=()
TMP=$(mktemp -d "${GATE_E_TMP:-$BC_WORK_ROOT}/gate-e.XXXXXX") || { echo "gate-e: cannot make a temp directory" >&2; exit 1; }
# bc-release records the root it is given and bc-serve compares it with the real path, so a work root named through a
# symlink would make the installed release refuse itself (BC_RELEASE_4).
TMP=$(realpath -- "$TMP") || { echo "gate-e: cannot resolve the temp directory" >&2; exit 1; }
cleanup() {
  # A failed run keeps its temp directory (the logs are the only evidence of why); a passing one is deleted.
  if [ "$KEEP" = 1 ] || [ "${#FAILS[@]}" -gt 0 ]; then echo "gate-e: kept $TMP" >&2; else rm -rf -- "${TMP:?}"; fi
}
trap cleanup EXIT

fail() { FAILS+=("$1"); echo "gate-e: FAIL: $1" >&2; }

# ---- 1. the three assets -------------------------------------------------------------------------------------------
assets() { gh release view "$TAG" --repo "$REPO" --json assets --jq '.assets[].name' 2>/dev/null; }
have_all() {
  local a; a=$(assets)
  grep -q '\.tar\.gz$' <<<"$a" && grep -q '\.tar\.gz\.sha256$' <<<"$a" && grep -q '\.receipt\.json$' <<<"$a"
}
deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
# --from DIR: assets packed by `release-bundle` from a local lane build; nothing is waited for or downloaded
until [ -n "${FROM:-}" ] || have_all; do
  if [ "$WAIT" != 1 ]; then echo "gate-e: $TAG does not have its three assets yet (use --wait)" >&2; exit 1; fi
  [ "$(date +%s)" -lt "$deadline" ] || { echo "gate-e: gave up waiting for $TAG's assets" >&2; exit 1; }
  sleep 60
done

# ---- 2. download, checksum, install, verify ------------------------------------------------------------------------
DL=$TMP/dl X=$TMP/x ROOT=$TMP/root
mkdir -p "$DL" "$X"
if [ -n "${FROM:-}" ]; then
  cp -- "$FROM"/*.tar.gz "$FROM"/*.tar.gz.sha256 "$FROM"/*.receipt.json "$DL"/ || { echo "gate-e: $FROM lacks the three assets" >&2; exit 1; }
else
  (cd "$DL" && gh release download "$TAG" --repo "$REPO" --clobber >/dev/null 2>&1) || { echo "gate-e: download failed" >&2; exit 1; }
fi
ARC=$(ls "$DL"/*.tar.gz 2>/dev/null | head -1)
REC=$(ls "$DL"/*.receipt.json 2>/dev/null | head -1)
[ -n "$ARC" ] && [ -n "$REC" ] || { echo "gate-e: the release's archive or receipt is missing after download" >&2; exit 1; }
ID=$(basename "$ARC" .tar.gz); ID=${ID##*-}; ID=${ID:0:8}
(cd "$DL" && sha256sum -c ./*.sha256 >/dev/null 2>&1) || fail "archive sha256 mismatch"
tar -xzf "$ARC" -C "$X" || { echo "gate-e: cannot extract the archive" >&2; exit 1; }
BR=$(find "$X" -name bc-release -type f | head -1)
[ -n "$BR" ] || { echo "gate-e: no bc-release in the archive" >&2; exit 1; }

install_out=$("$BR" install --tag "$TAG" --record "$REC" --archive "$ARC" --root "$ROOT" --sdk "$ROCM_PATH" 2>&1) \
  || fail "bc-release install exited nonzero"
grep -q '"status": *"verified"' <<<"$install_out" || fail "install did not report verified"
verify_out=$("$BR" verify --root "$ROOT" --sdk "$ROCM_PATH" 2>&1) || fail "bc-release verify exited nonzero"
grep -q '"status": *"verified"' <<<"$verify_out" || fail "verify did not report verified"

# ---- 3. one short lease per layout, including a separate capped start -----------------------------------------------------------------
BS=$ROOT/releases/$TAG/radiance_home/bin/bc-serve
[ -x "$BS" ] || { echo "gate-e: the installed root has no bc-serve" >&2; fail "no bc-serve in the installed root"; }

cat >"$TMP/start-one.sh" <<'EOF'
#!/bin/bash
# start-one.sh LAYOUT OUTDIR: start, wait for running, canary, stop; writes OUTDIR/result (key=value lines)
cfg=$1; o=$2; mkdir -p "$o" "$STATE/$cfg"
host_load() {
  { printf '== %s %s\nloadavg %s\n' "$1" "$(date -u +%FT%TZ)" "$(cat /proc/loadavg)"
    ps -eo pid,pcpu,comm --sort=-pcpu 2>/dev/null | head -12; } >>"$o/host-load.txt"
}
host_load before-start
t0=$(date +%s); state=down
# serve on a free port, never the shipped config's: an outgoing connection may hold that one. GATE_E_PORTS=LOW-HIGH names
# the ports this host allows; without it the OS assigns one.
port=$(python3 - "${GATE_E_PORTS:-}" <<'PY'
import socket, sys
low, _, high = sys.argv[1].partition("-")
for port in range(int(low), int(high or low) + 1) if low else [0]:
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            continue
        print(probe.getsockname()[1])
    break
else:
    sys.exit(1)
PY
) || { echo "gate-e: no free port in ${GATE_E_PORTS:-the OS range}" >"$o/serve.log"; echo state=down >"$o/result"; exit 0; }
# Only the second, untimed start changes the draft window.
extra=()
if [ "${3:-}" = repeat ]; then
  extra=(--set models.nemochonk.draft-window=fixed)
fi
# @layouts/heat/NAME is read from the folder above the arm file's own
cp -R -- "$LAYOUT_HEAT" "$(dirname "$o")/" || { echo state=down >"$o/result"; exit 0; }
if [ "${3:-}" = restore ]; then
  python3 "$RESTORE" arm "$BASE_LAYOUT" "$o/native-input.yaml" "$port" >"$o/serve.log" 2>&1 || { echo state=down >"$o/result"; exit 0; }
else
python3 "$ARM_YAML" "${extra[@]}" --base "$BASE_LAYOUT" --out "$o/native-input.yaml" \
  --set x-bigcherry.power.profile=stock --set "server.port=$port" >"$o/serve.log" 2>&1 || { echo state=down >"$o/result"; exit 0; }
fi
"$BS" serve "$cfg" --native-config "$o/native-input.yaml" --model-root "$BC_MODEL_ROOT" --run-dir "$o/run" --work-root "$STATE/$cfg" \
  >>"$o/serve.log" 2>&1 &
sp=$!
# wait while the serve process lives: the start ends by reaching running or by the process exiting (its own startup watchdogs
# bound a stuck start); a first start on a fresh work root measures the layout and takes longer than a start on a stored plan
while true; do
  kill -0 "$sp" 2>/dev/null || break
  "$BS" status --run-dir "$o/run" --json >"$o/status.json" 2>/dev/null
  if grep -q '"state": *"running"' "$o/status.json" 2>/dev/null; then state=running; break; fi
  sleep 2
done
t1=$(date +%s)
port=$(grep -o '"port": *[0-9]*' "$o/status.json" 2>/dev/null | head -1 | grep -o '[0-9]*$')
canary=""; tps=""; pps=""; load=""; load_rc=""; lpps=""; ltok=""
if [ "$state" = running ] && [ -n "$port" ]; then
  if [ "${3:-}" = restore ]; then
    python3 "$RESTORE" "$port" >"$o/load.txt" 2>"$o/load.err"; load_rc=$?
  elif [ "${3:-}" = repeat ]; then
    python3 "$LOAD" "$port" --repeat-only >"$o/load.txt" 2>"$o/load.err"; load_rc=$?
  else
  model=$(curl -s -m 30 "http://127.0.0.1:$port/v1/models" | grep -o '"id":"[^"]*"' | head -1 | cut -d'"' -f4)
  canary=$(curl -s -m 180 "http://127.0.0.1:$port/v1/completions" -H 'content-type: application/json' \
    -d '{"model":"'"$model"'","prompt":"The capital of France is","max_tokens":8,"temperature":0}' \
    | grep -o '"text":"[^"]*"' | head -1)
  # a quick decode-rate sample: 128 tokens at temperature 0, completion tokens over wall seconds (prefill is five tokens)
  d0=$(date +%s.%N)
  ntok=$(curl -s -m 300 "http://127.0.0.1:$port/v1/completions" -H 'content-type: application/json' \
    -d '{"model":"'"$model"'","prompt":"The capital of France is","max_tokens":128,"temperature":0,"ignore_eos":true}' \
    | grep -o '"completion_tokens": *[0-9]*' | head -1 | grep -o '[0-9]*$')
  d1=$(date +%s.%N)
  host_load after-decode
  [ -z "$ntok" ] || tps=$(awk -v n="$ntok" -v a="$d0" -v b="$d1" 'BEGIN { if (b > a) printf "%.1f", n / (b - a) }')
  # and a prefill sample: a prompt of about a thousand tokens (a sentence repeated), one generated token, prompt tokens over wall seconds
  pr=$(awk 'BEGIN { for (i = 0; i < 90; i++) printf "The quick brown fox %d jumps over the lazy dog near the old river bank. ", i }')
  p0=$(date +%s.%N)
  ptok=$(curl -s -m 300 "http://127.0.0.1:$port/v1/completions" -H 'content-type: application/json' \
    -d '{"model":"'"$model"'","prompt":"'"$pr"'","max_tokens":1,"temperature":0}' \
    | grep -o '"prompt_tokens": *[0-9]*' | head -1 | grep -o '[0-9]*$')
  p1=$(date +%s.%N)
  [ -z "$ptok" ] || pps=$(awk -v n="$ptok" -v a="$p0" -v b="$p1" 'BEGIN { if (b > a) printf "%.0f", n / (b - a) }')
  # the fixed load test (easy and real prompts, 1 and 8 at once, a long prompt beside up to four decoding, a repeat)
  python3 "$LOAD" "$port" >"$o/load.txt" 2>"$o/load.err"; load_rc=$?
  # a long prompt's prefill (about 32K tokens, one client), after the load test so it changes none of its figures; its
  # words differ from every earlier prompt, so nothing of it is already cached
  { printf '{"model":"%s","prompt":"' "$model"
    awk 'BEGIN { for (i = 0; i < 1450; i++) printf "Entry %d of the harbour log: the tide turned at noon and two barges waited for the pilot. ", i }'
    printf '","max_tokens":1,"temperature":0}'; } >"$o/long.json"
  l0=$(date +%s.%N)
  ltok=$(curl -s -m 600 "http://127.0.0.1:$port/v1/completions" -H 'content-type: application/json' --data-binary @"$o/long.json" \
    | grep -o '"prompt_tokens": *[0-9]*' | head -1 | grep -o '[0-9]*$')
  l1=$(date +%s.%N)
  [ -z "$ltok" ] || lpps=$(awk -v n="$ltok" -v a="$l0" -v b="$l1" 'BEGIN { if (b > a) printf "%.0f", n / (b - a) }')
  fi
  load=$(tail -1 "$o/load.txt")
fi
"$BS" stop --run-dir "$o/run" >"$o/stop.log" 2>&1; stop_rc=$?
wait "$sp"; serve_rc=$?
# Preserve the shipped timing workload and its observed agreement. A failed
# second start or missing result must never masquerade as an exact repeat.
if [ -z "${3:-}" ] && [ "$load_rc" = 0 ] && [[ "$cfg" == nemochonk-* ]] &&
   grep -Eq '^[[:space:]]+draft-window: *adaptive([[:space:]]|$)' "$o/native-input.yaml"; then
  load=${load/repeat=/adaptive_agreement=}
  r="$o/fixed/result"
  if STATE="$STATE/fixed" bash "$0" "$cfg" "$o/fixed" repeat &&
     grep -qx state=running "$r" && grep -qx stop=0 "$r" && grep -qx serve=0 "$r" &&
     grep -qx load_rc=0 "$r" && grep -Eq '^load=repeat=[0-4]/4 window=fixed failed=0$' "$r"; then
    load="$load $(sed -n 's/^load=//p' "$r")"
  else
    load_rc=1
    load="$load fixed_repeat_failed"
  fi
fi
# Independent of the timed arm and its measured plan. A VRAM-only hit cannot pass.
if [ -z "${3:-}" ] && [ "$load_rc" = 0 ] && [ "$stop_rc" = 0 ] && [ "$serve_rc" = 0 ]; then
  r="$o/restore/result"
  if STATE="$STATE/restore" bash "$0" "$cfg" "$o/restore" restore &&
     grep -qx state=running "$r" && grep -qx stop=0 "$r" && grep -qx serve=0 "$r" &&
     grep -qx load_rc=0 "$r" && grep -Eq '^load=return=0 reused=[1-9][0-9]* restored=[1-9][0-9]*$' "$r"; then
    load="$load $(sed -n 's/^load=//p' "$r")"
  else
    load_rc=1
    load="$load ram_restore_failed"
  fi
fi
# the whole KV cache the start made, all ranks together
kv=$(grep -o 'kv capacity: [0-9]* tokens' "$o/serve.log" | head -1 | grep -o '[0-9]*')
printf 'state=%s\nseconds=%s\ncanary=%s\nstop=%s\nserve=%s\ntps=%s\npps=%s\nload=%s\nload_rc=%s\nlpps=%s\nltok=%s\nkv=%s\n' "$state" "$((t1 - t0))" "$canary" "$stop_rc" "$serve_rc" "$tps" "$pps" "$load" "$load_rc" "$lpps" "$ltok" "$kv" >"$o/result"
EOF
chmod +x "$TMP/start-one.sh"

declare -A SECS TPS PPS LOADS LONGS
# the layouts keep their measured plans between releases (one directory a layout), so a start after the first reuses the
# last good plan and admission remains the safety net, instead of measuring again every run
STATE=${GATE_E_STATE:-$BC_WORK_ROOT/gate-e-state}

# the layouts this gate starts, from this checkout: a release carries none
LAYOUT_ROOT=$PWD/layouts/radiance
layout_file() { if [ -f "$LAYOUT_ROOT/production/$1.yaml" ]; then echo "$LAYOUT_ROOT/production/$1.yaml"; else echo "$LAYOUT_ROOT/test/$1.yaml"; fi; }
for c in "${LAYOUTS[@]}"; do [ -f "$(layout_file "$c")" ] || fail "$c: no layout file in $LAYOUT_ROOT"; done
LAYOUT_COMMIT=$(git log -1 --format=%h -- layouts/radiance 2>/dev/null)
[ -z "$(git status --porcelain -- layouts/radiance 2>/dev/null)" ] || LAYOUT_COMMIT=$LAYOUT_COMMIT+local
LAYOUT_DIGEST=$({ for c in "${LAYOUTS[@]}"; do sha256sum <"$(layout_file "$c")"; done; cat "$LAYOUT_ROOT"/heat/* | sha256sum; } | sha256sum | cut -c1-16)

# one digest over what runs: every file of bundle.json but the build record (it names the source slice), with the
# ROCm version, the layouts this gate starts and their files
PAYLOAD=""
if [ -x "$BS" ] && [ ${#FAILS[@]} -eq 0 ]; then
  PAYLOAD=$(python3 - "$ROOT/releases/$TAG/bundle.json" "${LAYOUTS[*]} $LAYOUT_DIGEST $(sha256sum <tools/lab/radiance/cache_restore.py)" <<'PY'
import hashlib, json, sys
m = json.load(open(sys.argv[1]))
rows = [f"{name} {f['sha256']} {f['mode']}" for name, f in sorted(m["files"].items()) if name != "bigcherry-build-metadata-radiance.json"]
print(hashlib.sha256("\n".join(rows + [m["rocm_version"], sys.argv[2]]).encode()).hexdigest()[:16])
PY
  ) || PAYLOAD=""
fi
if [ -n "$PAYLOAD" ] && [ "$FORCE" = 0 ] && [ -f "$STATE/last-pass" ]; then
  read -r passed_tag passed_payload <"$STATE/last-pass"
  if [ "$passed_payload" = "$PAYLOAD" ]; then
    line="${TAG#bc-radiance-} | $ID | - | - | SKIP: the runtime files and layouts equal $passed_tag's passing run (payload $PAYLOAD)"
    echo "$line"
    [ -z "$RESULT" ] || echo "$line" >>"$RESULT"
    exit 0
  fi
fi
if [ -x "$BS" ]; then
  ARM_YAML=$PWD/tools/lab/radiance/arm_yaml.py
  LOAD=$PWD/tools/lab/radiance/gate_e_load.py
  RESTORE=$PWD/tools/lab/radiance/cache_restore.py
  export BS BC_MODEL_ROOT ARM_YAML STATE LOAD RESTORE
  for cfg in "${LAYOUTS[@]}"; do
    if [ "${GATE_E_STOP_FIRST:-0}" = 1 ] && [ ${#FAILS[@]} -gt 0 ]; then exit 1; fi
    o=$TMP/out-$cfg
    base=$(layout_file "$cfg")
    agent-lease acquire gpu --ttl 15m --est 10m --wait --wait-timeout 4h \
      --purpose "Gate E $TAG start $cfg" -- env BASE_LAYOUT="$base" LAYOUT_HEAT="$LAYOUT_ROOT/heat" bash "$TMP/start-one.sh" "$cfg" "$o" >"$TMP/lease-$cfg.log" 2>&1 \
      || fail "$cfg: the leased start did not run (see lease output)"
    r=$o/result
    if [ ! -f "$r" ]; then SECS[$cfg]="-"; continue; fi
    get() { sed -n "s/^$1=//p" "$r" | head -1; }
    SECS[$cfg]=$(get seconds); TPS[$cfg]=$(get tps); PPS[$cfg]=$(get pps); LOADS[$cfg]=$(get load)
    lp=$(get lpps); lt=$(get ltok); kt=$(get kv); LONGS[$cfg]="prefill=${lp:--} prompt=${lt:--} kv=${kt:--}"
    [ "$(get state)" = running ] || fail "$cfg: never reached running"
    grep -q 'Paris' <<<"$(get canary)" || fail "$cfg: the canary text lacks Paris ($(get canary))"
    [ "$(get load_rc)" = 0 ] || fail "$cfg: the load test did not complete (${LOADS[$cfg]:-no output})"
    [ "$(get stop)" = 0 ] || fail "$cfg: stop exit code $(get stop)"
    [ "$(get serve)" = 0 ] || fail "$cfg: serve exit code $(get serve)"
  done
fi

# ---- 4. the result line ----------------------------------------------------------------------------------------------
if [ ${#FAILS[@]} -eq 0 ]; then verdict=PASS; else verdict="FAIL: $(IFS='; '; echo "${FAILS[*]}")"; fi
# the layouts after the two that have their own columns
rest=""
for c in "${LAYOUTS[@]:2}"; do rest+="; $c ${SECS[$c]:--} s, decode ${TPS[$c]:--}, prefill ${PPS[$c]:--}, load: ${LOADS[$c]:--}"; done
# one clause a layout for the long prompt's prefill and the cache size
long=""
for c in "${LAYOUTS[@]}"; do long+="; long $c: ${LONGS[$c]:--}"; done
line="${TAG#bc-radiance-} | $ID | ${SECS[flashnext-4gpu]:--} s | ${SECS[qwen27b-tp3-long-q8]:--} s | $verdict (decode tok/s: flashnext-4gpu ${TPS[flashnext-4gpu]:--}, qwen27b-tp3-long-q8 ${TPS[qwen27b-tp3-long-q8]:--}; prefill tok/s at about 1k tokens: ${PPS[flashnext-4gpu]:--}, ${PPS[qwen27b-tp3-long-q8]:--}; load flashnext-4gpu: ${LOADS[flashnext-4gpu]:--}; load qwen27b-tp3-long-q8: ${LOADS[qwen27b-tp3-long-q8]:--}$rest$long) payload ${PAYLOAD:--} layouts ${LAYOUT_COMMIT:--}"
flags=$(python3 tools/lab/radiance/comparison_records.py "$line" "$LAYOUT_ROOT" "$STATE") || flags=""
[ -z "$flags" ] || line+="; $flags"
echo "$line"
[ -z "$RESULT" ] || echo "$line" >>"$RESULT"
if [ ${#FAILS[@]} -eq 0 ] && [ -n "$PAYLOAD" ]; then
  mkdir -p "$STATE" && printf '%s %s\n' "$TAG" "$PAYLOAD" >"$STATE/last-pass"
fi
[ ${#FAILS[@]} -eq 0 ]
