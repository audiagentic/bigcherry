# RUM17 — actual RAD inventory and shared admission (2026-12-02)

Partial execution, not runtime qualification. Base a44aff5c6; installed bc-radiance-2041.3.0, upstream fe12b49a610b6b7f57f747a84369441a258fabe3, composed ABI 47, source slice 0f1438dc763c1b404af4b7a05baeddba, build plan c6f243cf55914c129ebbcbb125403424, binary SHA256 56d364b6ac86bfafba8641a180fe642ab6c50fd2edb3d71d7cbb25faff6677b1. rad-info tool from same slice, plan 2e7367ddc9e584ed0c8c84021eb98019. Inventory reads actual directory and encoding metadata, not filenames or weight payloads. Both new models have verified download receipts matching RUM17 pinned SHA256; older controls were not rehashed during the measurement lease.

| Container | Main + draft layers | Routed pairs in directory | Planes per matrix | Stored routed bytes |
|---|---|---:|---|---:|
| Qwen35 IQ8R | 40+1 | 10496 | 2 | 33533460480 |
| Qwen35 FP8 | 40+1 | 10496 | 2 | 33021591552 |
| Flash-Next FP8-IQ4R | 48+1 | 25078 | 4 | 63561093808 |
| Flash-Next HCBF16 | 48+1 | 25078 | 4 | 63561093808 |
| DeepSeek IQ2_XXS | 40 | 15360 | 6 | 150822051840 |
| DeepSeek DSpark MXFP4 | 3 | 384 | 2 | 7219445760 |

Directory shape includes draft layers; DeepSeek has 768 absent pairs in its 43x384 rectangle (3x128 draft experts), Flash-Next has 10 absent protected pairs. No half pairs observed. Do not assume draft/main geometry identical. IQ2_XXS uses grid/sign/scale planes, not W4NL64.

## Native parser and card-free preflight

Installed bc-serve explain --native-config (matched installed engine, model root, --json): Qwen IQ8R TP1 gfx1201, TP2 gfx1100 exact, Qwen FP8 TP1 gfx1201 and DeepSeek TP1 gfx1201 all PASS. Text-only diagnostic arms use max context 2048, one seq, batch 64, deterministic, no prefix cache, no speculation, mm-max-patches 0, expert_tiered, stock power, no helpers. Host pool overrides 16384 MiB Qwen TP1, 4096 TP2, 122880 DeepSeek (not measured admission). Qwen rope-scaling none, DeepSeek yarn:16:65536 plus ngram-placement disk. First missing RoPE and bare yarn attempts refused as expected. These checks validate parsed intent only, not graph declaration, kernel selection, fit, allocation, or inference. Installed executable needs the container-provided /opt/ffmpeg6/lib in LD_LIBRARY_PATH.

## Shared backend descriptor tests

Before and after: use existing bc::experts::Container and backend_accepts, compiled against ABI 47; all five files examined.

| Model | gfx1201 | gfx1100 | gfx1030 |
|---|---|---|---|
| IQ8R | refuse | refuse | refuse |
| FP8 | accept descriptor | accept descriptor | refuse |
| Flash-Next both | accept descriptor | accept descriptor | accept descriptor |
| DeepSeek | refuse | refuse | refuse |

No new format advertised. Actual provider layout/row support is separate. Existing FP8/W4 outcomes unchanged; RDNA2 quality gate still failed. Native IQ8R and IQ2 source rows are not runtime proof.

## Admission implementation (RV4935)

Shared describe_expert validates gate/up and down native encoding equality, declared plane counts, rank-2 shape and model-derived dimensions. backend_accepts scans all present pairs, refuses incomplete pairs and mixed encodings, skips absent pairs, and writes the descriptor only on success. The worker uses the same check before GPU provider setup; its duplicate scan is removed. No new format, ABI or loader. Provider layout checks remain authoritative.

Regression: existing bc_experts_test with new negative assertions against original experts.cpp exited -6 at the later malformed down matrix. Fixed source exited 0, including golden ownership and new shape/encoding/half-pair/absent-pair tests. Shared-reader probe against fixed source gave identical outcomes for all five containers. Worker hipcc C++17 gfx1201 syntax-only with ABI47 and matching generated v3 headers exited 0 (unused hip-link warning). No linked GPU runtime proof.

## Outstanding gates

Whole-GPU lease held by another RSC30 scaled soak. No GPU used or shared runtime altered. Native graph/row selection, local Qwen static and constrained pools, exact FP8 control, Flash-Next measured baseline, IQ8R remote backend/RCS27 parity, DeepSeek measured admission and text inference, IQ2 remote provider, independent DSpark/vision and RHP12 gates remain open. Disk Engram parser admission is not a 180 GB fit proof. RUM17 remains pending. Raw metadata, diagnostic YAML and command logs retained in task scratch. No model files changed.
