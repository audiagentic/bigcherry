# GPU-free helper-first implementation sequence

Base 48e796468, upstream Radiance fe12b49a610b6b7f57f747a84369441a258fabe3 ABI46, installed bc-radiance-2041.3.0 composed ABI47, slice 0f1438dc763c1b404af4b7a05baeddba. Planning and metadata preparation only; no GPU acquisition, runtime changes or new builds.

Native tooling validated: tools/CMakeLists.txt:24 links whole rad_core; core/build/startup.cpp:248/393/460 owns plugin loading, container source and declaration. tests/CMakeLists.txt:130-159 masks ROCR_VISIBLE_DEVICES=99 for unit tests, RAD_TEST_STRICT=1. RAD_WITH_HIP=OFF gives host build; explicit GPU_TARGETS permits later compilation without GPU execution. Native rad-kbench --skeleton returns before plugin loading; --record uses seeded weights, not model payload (tools/rad_kbench.cpp:2552-2559,2224-2248,2607-2655). Specify --num-speculative-tokens 0 and --mm-max-patches 0; defaults may declare drafter/media. Neither host references nor compiled rows establish device support.

## F0 actual preparation
Same-slice rad-kbench from build plan 2e7367ddc9e584ed0c8c84021eb98019, GPU masks 99, OMP_NUM_THREADS=2. Ran native --skeleton for three actual files, all exit 0. Outputs in task scratch helper-cardfree-first (not in Git).
| Model | Logical bytes | Allocated bytes |
|---|---:|---:|
| Qwen35 IQ8R | 37625835520 | 11718656 |
| Flash-Next HCBF16 W4 | 122598637568 | 19279872 |
| DeepSeek IQ2 | 278197639056 | 13250560 |

Total physical 44249088 bytes (42.20 MiB). Sparse files preserve directory only; MUST NOT serve or use for real weights. Actual source receipts, prior #2045 parser and inventory retained. Qwen/DeepSeek verified prior receipts, no rehash of 416+ GB payloads. F0 baseline freeze and full legacy deletion register still pending, not a completed F gate.

## Offline delivery gates
| Gate | Owner | Output |
|---|---|---|
| F0 | RUM19/RUM17 | Pin/model/qualified baseline receipts, deletion inventory; skeletons ready |
| F1 | RUM19 | Matched native host with real shared routed declaration and issue, red/green host tests; no duplicate compute |
| F2 | RUM14 | Single production selected loader exercised by engine/refill/helper; bounded real-payload bytes/layout and failures |
| F3 | RUM19 | Static ticket/ownership/transport and native context integration, host event and exact merge tests |
| F4 | RUM17/RCS27 | Actual metadata declarations, native reference fixtures, compile/row/layout/activation/plane receipts and explicit missing coverage |
| F5 | RHP12/RUM19 | Independent review, reproducible test commands, paired schedule/metrics and resource budget, GPU handoff |

F1/F2 sequential; F0 model evidence and F4 independent declaration prep overlap. F3 requires F1/F2 interfaces. F5 review all affected static cells before GPU. No silent pass for missing host/device row; unresolved cells explicitly blocked, independent supported cells proceed. Source-only proof and CPU issue separate from device parity.
## Hardware handoff (not executed)
W4 baseline static cutover -> Qwen IQ8R native and helper -> DeepSeek text IQ2 independently if admitted. Use existing RHP12 gates, RCS27 exact rows, 180 GB host limit, no forced fourth card, measured per-BDF allocations and PCIe pressure; speculation/vision off initially. Later DSpark/vision and dynamic moves retain independent gates. Delete legacy active path after parity; matched-bundle rollback and upgrade/shared-kernel proof. No unrelated provider, serving, TP or KV refactors. Preserve all earlier acceptance criteria and C06/LTX02 later hardware work.

Resource discipline: no device initialization or GPU lease in offline stages; strict CPU-only build and masked tests, separate task build/scratch, cap jobs/OMP and bounded payload windows, avoid large model mappings being touched and heavy work beside active soak. Compile-only device candidate checks with explicit targets; no running GPU test binaries. Save logs and exit/skip status. Do not alter installed runtime or shared build trees.

## Next-agent handoff (start here)

Start a fresh isolated task worktree from current origin/main. Read AGENTS.md, docs/reference/agents/WORKFLOW.md and PLANNING_ACCESS.md; RUM16 Delivery A, RUM19 F0/F1, RUM14 F2, RUM17 F4 and docs/evidence/2026-12-02-helper-first-review/README.md. Use Planning API and Ledger for substantive changes. First task: RUM19 F0/F1 only; no additional format backend or broad refactor.

F0 remaining: verify installed receipt, pinned source/ABI, selected W4 checkpoint and matched measured baseline (REL02 regression and RHP12 receipts). Inventory Runner computation, loading, layouts, row selection, lane and ownership code as delete/retain/replace with current consumers. Record exact identities and unresolved evidence.

F1: build host-only native graph host from approved source in task-owned build/scratch (RAD_WITH_HIP=OFF; ROCR_VISIBLE_DEVICES=99; HIP_VISIBLE_DEVICES=99; RAD_TEST_STRICT=1; bounded jobs/OMP). Begin with native host_experts_test.cpp, runtime_test.cpp and core/build/startup.cpp. Prove actual shared native declaration/issue with real reference kernels and external routes; missing native row is BLOCKED, not a reason for a custom executor. Return source/patch diff, commands, exit/skip status, mutation-sensitive tests, native row/operand receipt and remaining F2 interface questions. Review and merge separately before F2/F3 integration.

Prior skeletons/logs: the configured work root under tmp/bigcherry/helper-cardfree-first (scratch, not committed). Regenerate with same-slice rad-kbench -m <original.rad> --skeleton <task-owned-output.rad> if absent. They are not weight payloads. Draft #2045 is historical evidence, not a format extension to merge. No GPU lease, real device initialization, full model load, installed runtime changes, live moves or unrelated cleanup in F0-F5. Only after F5 independent review qualify hardware per RUM17/RHP12; host results cannot close these plans.

## Final readiness review (RV4938, base 5df41c55b)

The current helper build is NOT a native core host: components/moe-remote/CMakeLists.txt:9-60 uses the installed ABI in a separate CXX/HIP project. tools/bigcherry/campaign/runtime_bundle.py:125-190 installs a runtime-prefix and separately configures components; core static archive is not in the public SDK. F1 prove native CMake target with whole-archive rad_core and ENABLE_EXPORTS, matching transitive dependencies. Use the managed build-input/repo-path integration precedent in engine.toml (recorder/kv-cache). Do not hand-link archives or build another core. F3 prove existing output staging, source/cache identity, actual DSO load and unique helpers/r3_moe_worker output. Keep transport plugin separate. Architecture unchanged; implementation proof still pending.

F1 may use bounded synthetic prebound native operands and BF16 for the smallest real host issue proof; F2 production loader uses actual payloads. W4 codebook reference exists (libref/ref_registry.cpp:3322), but host_experts_test may skip missing gated_had_quant_i8g and GGML reference requires REF_HAVE_GGML. Actual row/schema/chain failures must be explicit, BF16 not quantised-format qualification. Full rad_tools_declare invokes the architecture, so expert-only declaration must reuse the native routed arm through Builder, not declare a whole model. F4 uses instances=false for declarations (startup.h:131-137), no device DSO initialization; fresh process per hierarchy/home because registry is process-global. No GPU probe or launch.

F0 baseline caution: REL02 candidate d63324372ee4746a3f51c8795350292f used 4gpu stock/policy-off Flash-Next; not a current matched 2041.3.0 static helper receipt. Historical dense 27B KLD is not MoE quality, RHP22 and #1855 failures remain. REL02 efficient R9700 -100 mV later caused silent reply deviation (REL02 closure); record safe stock/current qualified setting, not old voltage. Do not force a fourth card. Missing compatible measured baseline is pending leased A/B after F5, not an offline pass or blocker. Common F1-F3/F5 review before any GPU; eligible W4/Qwen may progress independently of blocked IQ2/other ISA cells. REL04 follows REL02 closure and points to RUM16-S (RSC29 superseded); old November roadmap not controlling helper order. No changes to runtime, models or GPU usage in review.
