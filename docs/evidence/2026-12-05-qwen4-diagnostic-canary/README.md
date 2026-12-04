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
