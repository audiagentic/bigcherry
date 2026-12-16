#!/usr/bin/env bash
# Where a decode step of one layout goes: start it as a lab run with the helpers' lane trace, drive one decode stream and
# split the engine's wait from the helpers' own time (step time only without helpers). Instrumented: never quote its step time as performance.
#   step-split.sh BUILD LAYOUT.yaml OUT [MAX_TOKENS]
# BUILD is a complete build or installed release prefix; LAYOUT.yaml is a shipped config or a variant of one; OUT must not
# exist. Needs the layout's cards to itself (call it under the host's lease) and the ROCm environment. BC_MODEL_ROOT names
# the model store. The plan is measured afresh and never stored (a lab-profile start).
set -euo pipefail
BUILD=${1:?build prefix} LAYOUT=$(realpath "${2:?layout yaml}") OUT=${3:?out dir} TOKENS=${4:-400}
: "${BC_MODEL_ROOT:?the model store}"
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
mkdir "$OUT"; OUT=$(realpath "$OUT")
BS=$BUILD/radiance_home/bin/bc-serve
name=$(basename "$LAYOUT" .yaml)
free_port() { python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
port=$(free_port)
printf '%s\n' '{"diagnostics":{"lanes":{"trace_level":1}}}' >"$OUT/trace.json"
# The lane trace is the helpers' and a layout without one refuses it: the cards beyond the model's ranks are helpers.
trace=()
python3 -c '
import sys, yaml
doc = yaml.safe_load(open(sys.argv[1]))
sys.exit(0 if len(doc["cards"]) > sum(m.get("tp", 1) for m in doc["models"].values()) else 1)' "$LAYOUT" &&
  trace=(--lab-experiment "$OUT/trace.json")
python3 tools/lab/radiance/arm_yaml.py --base "$LAYOUT" --out "$OUT/native-input.yaml" \
  --set x-bigcherry.power.profile=stock --set "server.port=$port"
"$BS" serve "$name" --run-dir "$OUT/run" --work-root "$OUT/work" --model-root "$BC_MODEL_ROOT" \
  --engine-binary "$BUILD/bin/radiance" --native-config "$OUT/native-input.yaml" ${trace[@]+"${trace[@]}"} \
  >"$OUT/owner.log" 2>&1 &
owner=$!
stop() { "$BS" stop --run-dir "$OUT/run" >/dev/null 2>&1 || true; wait "$owner" || true; }
trap stop EXIT
until "$BS" status --run-dir "$OUT/run" --json 2>/dev/null | grep -q '"state": *"running"'; do
  kill -0 "$owner" 2>/dev/null || { tail -n 20 "$OUT/owner.log" >&2; exit 1; }
  sleep 2
done
python3 - "$port" "$TOKENS" >"$OUT/step.txt" <<'PY'
import json, re, sys, urllib.request
port, tokens = sys.argv[1], int(sys.argv[2])
base = f"http://127.0.0.1:{port}"
def get(path):
    return urllib.request.urlopen(base + path, timeout=60).read().decode()
def counter(text, name):
    return sum(float(v) for v in re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})? (\S+)$", text, re.M))
model = json.loads(get("/v1/models"))["data"][0]["id"]
body = {"model": model, "temperature": 0, "max_tokens": tokens, "ignore_eos": True,
        "messages": [{"role": "user", "content": "Explain in detail how a suspension bridge carries its load."}]}
request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
usage = json.load(urllib.request.urlopen(request, timeout=900))["usage"]
if usage["completion_tokens"] < tokens:
    sys.exit(f"the stream stopped at {usage['completion_tokens']} of {tokens} tokens")
metrics = get("/metrics")
steps = counter(metrics, "radiance:engine_steps_decode_total")
seconds = counter(metrics, "radiance:engine_step_seconds_decode_total")
print(f"decode steps {int(steps)}, {1000 * seconds / steps:.2f} ms a step (instrumented), {tokens} tokens")
PY
# the helper logs of the served start, in helper order (none on a layout without helpers)
mapfile -t logs < <(python3 -c '
import json, re, sys
rows = [p for p in json.load(open(sys.argv[1]))["processes"] if re.fullmatch(r"helper\d+", p["role"])]
print("\n".join(p["log"] for p in sorted(rows, key=lambda p: int(p["role"][6:]))))' "$OUT/run/session.json" | grep . || true)
stop
trap - EXIT
cat "$OUT/step.txt"
if [ ${#logs[@]} -gt 0 ]; then python3 tools/lab/radiance/helper_trace_split.py "${logs[@]}" | tee "$OUT/helpers.txt"; fi
