# ENG14 — DFlash2 matched-prefix candidate recall

This is an **offline feasibility screen**, not a tree-verification implementation.
Do not use a capture run for throughput measurements. The production patch
selection is unchanged; only the `qwen4-candidate-recall` experiment contains
`rad0105_candidate_recall`. No GPU is required for the parser or tests.

## Short GPU capture on the serving host (operator only)

Run from the owning BigCherry worktree, with the GPU measurement lease and
the same Qwen4 IQ8R DFlash2 checkpoint, kernels, native configuration and
helper routing as the measured serving control. In particular, a previous
private runtime without `rad0105` **cannot** produce this capture. Build
from the opt-in experiment, and use the resulting verified runtime with
the exact matching native component/plugin set. This command only prepares
a build; it does not start GPUs:

```sh
export BIGCHERRY_ENVIRONMENT="${BIGCHERRY_ENVIRONMENT:?set to the host's private environment file}"
PYTHONPATH=tools python3 -m bigcherry --engine radiance build \
  --lane radiance:stock:linux-radiance --experiment qwen4-candidate-recall
```

Set these **local** variables to the resulting compatible build, the existing
tested baseline native config, model-root, work-root and a fresh private run
directory. Do not commit these local values. The baseline config should be
the TP2 XTX / R9700 helper IQ8R DFlash2 arm, with only its
`num-speculative-tokens` changed between 3 and 7. Avoid any concurrent
requests, draft-window adaptation, dynamic short blocks or sampling for
this first screen.

```sh
export BUILD="${BUILD:?set to patched, compatible serving runtime}"
export BASELINE_YAML="${BASELINE_YAML:?set to tested native YAML}"
export MODEL_ROOT="${MODEL_ROOT:?set to model directory}"
export WORK_ROOT="${WORK_ROOT:?set to private work root}"
export RUN="${RUN:?set to a fresh private capture directory}"
export PORT="${PORT:?set to a free serving port}"
export DEPTH="${DEPTH:?set 3, then 7}"
export TOPK="${TOPK:?set the full df_cand/df_unary width from graph declaration}"
mkdir -p "$RUN/configs" "$RUN/dumps" "$RUN/work"
sed -e "s/num-speculative-tokens: [0-9][0-9]*/num-speculative-tokens: $DEPTH/" \
    -e "s/port: [0-9][0-9]*/port: $PORT/" "$BASELINE_YAML" > "$RUN/configs/baseline.yaml"
# Keep the probe at INFO: TRACE logs prompt token IDs.
export RADIANCE_LOG=info RADIANCE_CANDIDATE_RECALL=1
export RADIANCE_DUMP_BUF="df_cand:$DEPTH,df_unary:$DEPTH,dflash_tokens"
export RADIANCE_DUMP_DIR="$RUN/dumps"
# The buffer probe caps each tensor read: must cover all DEPTH candidate rows.
export RADIANCE_DUMP_BYTES="$((DEPTH * TOPK * 4))"
export PYTHONPATH=tools
agent-lease acquire gpu --ttl 15m --est 4m --purpose "DFlash2 candidate recall" --wait -- \
  python3 -B tools/lab/radiance/candidate_recall_serving_run.py \
    --build "$BUILD" --config "$RUN/configs/baseline.yaml" \
    --model-root "$MODEL_ROOT" --work-root "$RUN/work" \
    --output "$RUN" --port "$PORT" --prompt-words 256 --max-tokens 128 --seed 7
python3 tools/lab/radiance/candidate_recall.py assemble \
  --log "$RUN/server/engine-0.log" --dump-dir "$RUN/dumps" \
  --depth "$DEPTH" --topk "$TOPK" --output "$RUN/d$DEPTH.jsonl"
```

The launcher above invokes the existing `bigcherry.bench.served_run` and
`bigcherry.bench.stream_bench` libraries, and always stops the server through
`bc-serve stop`; it does not create a second server implementation.
`engine-0.log` is the rank-0 engine log in the existing server run directory;
check the manifest if the owner selected a different filename. Validate the
capture has precisely one matching query per verified step and that the
saved native config really ran the requested depth.

Repeat the capture with `DEPTH=7`, a **new** `RUN` and new free `PORT`
(and set `DEPTH=3` for the first run). Obtain `D3_MS` and `D7_MS` from
separate, otherwise identical **untraced** serving runs; the capture's
synchronous binary copies make its own step time invalid for break-even.
Then:

```sh
python3 tools/lab/radiance/candidate_recall.py analyse \
  --capture "$D3_RUN/d3.jsonl" --capture "$D7_RUN/d7.jsonl" \
  --step-ms "3=$D3_MS" --step-ms "7=$D7_MS" \
  --output "$REPORT_JSON"
python3 -m unittest discover -s tools/lab/radiance \
  -p test_candidate_recall.py -v
```

The analyser refuses malformed/missing target records, mismatched proposals,
duplicate candidates, impossible accepted paths and nonfinite unary scores.
The output contains token **IDs**, scores and sequence/step IDs only; it
contains no prompt text. Keep raw engine logs and binary probes private,
since they contain generation token IDs.

## What the estimates mean

Measured linear d3 and d7 acceptance comes from independent matched-context
captures. A candidate is *reached* only when every earlier drafted token
matched the target. A rejected position is known along that prefix, but
candidate distributions or target choices **after re-rooting onto another
branch are not observed**. An alternative token present at a reached
position is a possible **one-token rescue** if included in a hypothetical
tree, not evidence of continued acceptance down that new branch.

For each tree node budget (3/7/15/31) and each source depth, the proxy keeps
the observed original chain, ranks extra one-edge alternative leaves by
`df_unary` softmax weights multiplied along the observed prefix, and counts
at most the first rescued mismatch. It cannot infer off-path continuation,
real best-first tree selection, branch-dependent GDN/convolution/HC state,
or page-4 tree-attention cost. A tree budget below a source chain's length
uses only its observed prefix; it is **not** a fully optimized smaller tree.
These estimates are censored, neither true tree expectation nor rigorous
upper/lower bounds.

For source depth `d`, with measured mean accepted `a_d`, source step
time `T_d`, and d3 reference `a_3,T_3`, the report's break-even **extra
verify time per step** is:

```text
delta_T_max = T_3 * (1 + estimated_accepted) / (1 + a_3) - T_d
```

This assumes greedy one-sequence decode, one guaranteed target token per
step, identical costs outside the added verification, and stable workload
and target behavior. A negative number means the arm already loses the
d3 tokens-per-ms comparison at zero added verify cost. This is a go/no-go
heuristic for the kernel investigation, not a speedup prediction.
