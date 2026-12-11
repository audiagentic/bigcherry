#!/usr/bin/env bash
# RUM22 DIAGNOSTIC canary (explicit helper budgets, not config): one DeepSeek IQ2 start on the installed 2090.3.1 (XTX pair ranks, R9700 head + 6900 XT tail helpers).
# Runs under `agent-lease acquire gpu ...`. Starts only through bc-serve (it owns and stops its children); this script
# never signals a process itself. Stops at the first failure and keeps the refusal text verbatim in $OUT/first-failure.txt.
set -u
RR=<work-root>/installed-radiance/releases/bc-radiance-2090.3.1
SERVE=$RR/radiance_home/bin/bc-serve
HERE=<dev-root>/tmp/bigcherry/rum22
OUT=$HERE/canary2-$(date -u +%Y%m%dT%H%M%SZ)
RUN=$OUT/run
mkdir -p "$OUT" "$RUN" "$OUT/work"
log() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$OUT/canary.log"; }
stop_session() {
  if [ -d "$RUN" ]; then timeout 300 "$SERVE" stop --run-dir "$RUN" >> "$OUT/stop.log" 2>&1; log "stop rc=$?"; fi
  rocm-smi --showmeminfo vram >> "$OUT/after-stop-vram.txt" 2>&1
}
trap stop_session EXIT
log "release $RR"; cp "$HERE/cfg/dsB.yaml" "$OUT/config.yaml"; sha256sum "$HERE/uniform.hot-first" >> "$OUT/canary.log"
rocm-smi --showmeminfo vram > "$OUT/before-vram.txt" 2>&1
# S0: offline admission (no GPU), must pass before anything starts
HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 timeout 120 "$SERVE" explain dsB --native-config "$HERE/cfg/dsB.yaml" \
  --model-root <models-root> --set "memory.helper_budgets_mib=[28985,12496]" --json > "$OUT/explain.json" 2> "$OUT/explain.err"
rc=$?; log "explain rc=$rc"
if [ $rc -ne 0 ]; then cp "$OUT/explain.err" "$OUT/first-failure.txt"; log "STOP: explain refused"; exit 1; fi
# S1: start (detached; returns once running (0) or failed (1)); no power apply flag
( while sleep 10; do date -u +%T; ps -eo rss,comm --sort=-rss | head -n 6; rocm-smi --showmeminfo vram | grep -i "used"; done ) > "$OUT/memory-samples.txt" 2>&1 &
SAMPLER=$!
timeout 900 "$SERVE" start dsB --native-config "$HERE/cfg/dsB.yaml" --model-root <models-root> --set "memory.helper_budgets_mib=[28985,12496]" \
  --run-dir "$RUN" --work-root "$OUT/work" > "$OUT/start.out" 2> "$OUT/start.err"
rc=$?; log "start rc=$rc (96 canary, 97 plan, 98 busy)"
if [ $rc -ne 0 ]; then
  { echo "start rc=$rc"; echo "--- stderr"; cat "$OUT/start.err"; echo "--- stdout"; cat "$OUT/start.out"; } > "$OUT/first-failure.txt"
  kill "$SAMPLER" 2>/dev/null; log "STOP: start refused, see first-failure.txt"; exit 1
fi
"$SERVE" status --run-dir "$RUN" --json > "$OUT/status.json" 2>&1
# S1b: one short completion so the first attention/indexer ops run on the XTX ranks
sleep 5
curl -sS --max-time 180 http://127.0.0.1:18418/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"deepseek","messages":[{"role":"user","content":"Name three primary colours."}],"max_tokens":24,"temperature":0}' \
  > "$OUT/completion.json" 2> "$OUT/completion.err"
rc=$?; log "completion rc=$rc"
if [ $rc -ne 0 ] || ! grep -q '"content"' "$OUT/completion.json"; then
  { echo "completion rc=$rc"; cat "$OUT/completion.err" "$OUT/completion.json"; } > "$OUT/first-failure.txt"
  log "STOP: completion failed"
fi
sleep 20
kill "$SAMPLER" 2>/dev/null
exit 0
