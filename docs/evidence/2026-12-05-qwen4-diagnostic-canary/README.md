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
