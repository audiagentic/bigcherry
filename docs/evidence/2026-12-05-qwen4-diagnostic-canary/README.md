# Qwen4 diagnostic canary — 2026-12-05

**NOT WORKING: step 1, bundle build/configure failure.** No model load,
declaration, admission plan, kernel issue or inference step was attempted.

Requested composition: current release 2041.19.3 plus opt-in
`qwen4-converter-bridge`, pin `fe12b49a610b6b7f57f747a84369441a258fabe3`,
ABI47. Installed release plan is `f648390a05af51557f04cde9bc100ee4`;
its source slice is `c48f6564f5494b880641a16fec1ab144`.
Attempted native lane: `radiance:stock:linux-radiance+qwen4-converter-bridge`.
Generated source: `7b60e5f2177b0c7ad5c930824a48c6ec`; build plan:
`333504db86ae72c15e7aff2a892b252c`. No consumable bundle was published.

Command (repository root):

```sh
PYTHONPATH=tools python -m bigcherry build --lane radiance:stock:linux-radiance --experiment qwen4-converter-bridge --run-id RSC35
```

Exact failure:

```text
CMake Error at CMakeLists.txt:295 (message):
  RAD_WITH_FFMPEG=ON but
  libavformat/libavcodec/libavutil/libswscale/libswresample were not found.
```

The command exited 1. Full raw log is retained at
`artifacts/logs/manual/qwen4-diagnostic-canary/build.log`, SHA-256
`6317b5fcee264c40789559f92cd0ed788020e4adfa2d2ea93904800db88b15a8`.
Smallest fix: provide the required FFmpeg development libraries in the build
environment, preserving `RAD_WITH_FFMPEG=ON`, then rerun the same native build.
No source fix is justified; package installation was not attempted after the
brief's first-failure stop gate.

Intended config: `experiments/radiance/RSC35-qwen4-qualification/r9700.yaml`:
R9700 only, 40 GiB host pool, context 4096, one sequence, BF16 KV, spec0,
no helpers. Candidate identity from prior evidence (not rehashed here):
58,882,686,976 bytes, SHA-256
`67a2851666f030e4542354a69355fff58a2dd1bb288eb3c6282b3d3fcc546d2b`.

Steps 2–3 skipped because step 1 failed. Canary prompts/answers: none.
Seconds to running and peak host/VRAM: unmeasured. No GPU lease acquired,
no server started, installed release unchanged. Code added/removed: 0/0.
This failure does not establish a model or device defect.

## Continuation B: build and explain pass; owner invocation fails

**NOT WORKING: step 3, owner invocation before declaration/admission.**
The FFmpeg dependency blocker above is resolved. Native build invocation
`RSC35-canary-b` passed in 1,245.8 seconds with FFmpeg enabled, using the
build tooling's captured CMake prefix environment and FFmpeg 6 development
libraries. The original run ID refused an existing log directory; a unique
invocation ID preserved that prior evidence without source changes.

Composition: branch base 2041.19.3 plus `qwen4-converter-bridge`, same pin
and ABI47 as above; source slice `9e120be73d03408da0dc79da9167e165`,
build plan `70aa5c3d4d09fac4a1c5f81dd2b38d14`, effective build
`1363b971675bde6f830fb439989aa7ec`. Engine SHA-256:
`0dff35f92cb231e6ed947957c7c82e06e301cee75196a9f536acf3c811577653`.
The installed current release became 2041.19.4 during this build; this pass
did not modify it. The experiment owner retains this branch's older serving
composition. Follow-up must reconcile that composition before claiming the
2041.19.4 admission behavior; no page-cache workaround was applied.

Step 2: experiment bundle's own `bc-serve explain r9700`, original native
YAML above, candidate RAD, explicit experiment engine and runtime home
passed (exit 0). Fractional reserve resolved to 38,614 MiB; host pool
40,960 MiB. This is offline reconciliation, not measured fit.

Step 3: acquired only the R9700 lease and attempted native `serve` with the
same engine, runtime home, native YAML and model root. It exited 2:

```text
bc-serve: serve: no --configs or BIGCHERRY_CONFIGS and executable is not a verified release prefix
```

The command omitted `--configs`. Smallest correction is to add
`--configs experiments/radiance/RSC35-qwen4-qualification`; no source fix is
justified. Stopped at this failure per brief. No engine started, no
convert/load/declare/plan/kernel/step defect established. Owner elapsed
1.024 seconds; time to running, host peak and active VRAM peak unmeasured.
Observed baseline VRAM 59,924,480 bytes. Stop returned 0 (no session owner),
and lease status was free afterward. No prompts were sent; temperature-0
canary and BF16 comparison remain unperformed. Code added/removed: 0/0.

Raw build, explain, serve, lease, stop and result records are retained in
the task's work-root run directory; their absolute locations are in the
coordinator report. No PR or push requested for this pass.

## Continuation C: diagnostic text canary passes

**WORKING: measured R9700 diagnostic start and three coherent temperature-0
answers.** Earlier failures above remain historical evidence.

Merged fresh `origin/main` without conflicts (merge `47afa74b6`), including
2041.19.4's removal of the MemFree admission floor. Detached native invocation
`RSC35-canary-c` passed in 22.86 s with FFmpeg enabled; native tooling reused
cached artifacts and rebuilt serving. No installed release files changed and
no page-cache workaround was used. Composition: Radiance pin and ABI47 above,
plus `qwen4-converter-bridge`; source slice
`9e120be73d03408da0dc79da9167e165`, build plan
`3f4b61aa33ac177477ad34d52331399f`, effective build
`1363b971675bde6f830fb439989aa7ec`, runtime bundle
`36de0760426f46c6bb9149afb984959b`. Published engine SHA-256:
`d52bb9569a8673cbfd8f76745c7d6939dc9ba9521c212a06a03dd241701a1b46`.

Offline `explain` passed. Native `serve r9700` used explicit
`--configs experiments/radiance/RSC35-qwen4-qualification`, the original
`r9700.yaml`, candidate model root, experiment engine and runtime home.
Only the R9700 lease was acquired (90-minute TTL). Measured admission reduced
the authored 40,960 MiB host pool to 33,975 MiB. Admitted KV capacity was
4,140 tokens (144.94 MiB), with context4096, seq1, BF16 KV, spec0, no helpers.

Owner reached `running` after **42.718 s**; engine-start-to-ready was 24.004 s.
Peak sampled process-family RSS was **60,120,006,656 bytes (55.99 GiB)**;
peak sampled device VRAM was **33,959,428,096 bytes (31.63 GiB)**. These are
observed samples, not allocator totals or guaranteed instantaneous maxima;
RSS includes mapped model pages and may count shared pages more than once.
Sampling occurred during owner polling and after each request.

All requests used chat completions, temperature 0, max_tokens96:

- Prompt: "The capital of France is"
  Answer: "Paris.\n\nIt's France's capital and largest city, sitting in the north-central part of the country along the Seine River. It's also the country's political and cultural center, home to"
  Finish: `length`.
- Prompt: "If Ana has 3 apples and gives 1 away, how many remain? Answer briefly."
  Answer: "2 apples."
  Finish: `stop`.
- Prompt: "Write one sentence about why plants need sunlight."
  Answer: "Plants need sunlight because their leaves use light energy to power photosynthesis, converting carbon dioxide and water into the sugars that fuel their growth and release the oxygen we breathe."
  Finish: `stop`.

The Paris answer is coherent but truncated at the token limit; the other two
completed normally. No same-checkpoint BF16 comparison was performed; this
establishes a short diagnostic canary, not full numerical quality, TP2, MTP,
helper, long-context or production qualification. No kernel failure occurred,
so row bisection was unnecessary. Stop and owner exit both returned 0; the
R9700 lease was free afterward. Code added/removed: **0/0**.

Raw evidence is retained in the work-root `qwen4-diagnostic-canary-c` run
(coordinator report records its location), including command harness, build,
explain, serve, status, measurement attempts, engine logs, responses and stop.
Selected SHA-256 receipts:

- `build.log`: `b37a0b29b3d88f493d5f9a55f23e955a16bb244af33b6c8ac3202201c15fc9b9`.
- `explain.log`: `892e4b4d456ce65d1318f7306c239ac3b0d6248228be95599783f8b2e0a1eb8c`.
- `serve.log`: `ff1ced3cb88f38786f91c0eeaa3393ab177920a5b0c4aa17cbf612527502fe9e`.
- `status.json`: `843ebcd5ff9b46c6fe7f2d6e6f3ed2f94b7e8246f38a345fdb08e2a037ad6ef1`.
- `result.json`: `9e18255d2d1a2e536ec240920dda97d2ad6a7694f442bfc8d29af4c9e80cb368`.
- `stop.log`: `f247a76b2893208aae7751dbf51f4c495efacfb6d9e743802870300f31ac45c8`.
