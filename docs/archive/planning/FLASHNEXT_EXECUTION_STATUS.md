# Flash-Next four-GPU plan reconciliation — 2026-11-10

**Historical snapshot — 2026-12-18:** This document records earlier execution status, not the current work queue. Consult current active plan items, including [RUM53](../../planning/completed/patching-radiance-upstream/RUM53.md) and [RUM52](../../planning/completed/patching-radiance-upstream/RUM52.md), and their acceptance gates. Historical results below are retained for provenance.

Host: two gfx1100 RX 7900 XTX head helpers, gfx1201 R9700 engine and gfx1030 RX 6900 XT tail. This is a docs-only investigation: no GPU, no lease, no new benchmark. Scope evidence: plan item Validation/Acceptance/Notes, merged git history, layouts and calibration records, release ledger, and actual results under ${BC_WORK_ROOT}/runs. Use the linked plan items as the action queue, not the obsolete standing to-do list.

**State discipline:** State in file is the actual frontmatter. Partly means implementation or measurement exists but not all Acceptance Criteria have been demonstrated. A pending file with partly shipped work is *progress-stale*, not automatically completed. A merged slice alone cannot justify a terminal state.

## Top eight genuinely open performance actions

| Priority | Item(s) | Specific action | GPU lease? |
| --- | --- | --- | --- |
| 1 | RHP11, RHP09 | Explicit on/off/not-applicable/degraded placement state and bounded calibration; safety across helper roles and all supported architectures | No for fake/card-free tests, yes for hardware acceptance |
| 2 | RHP09, RHP12 | RHP22 verdict FAIL; qualify frozen warmed and actual mid-scoring moves before default-on | Yes |
| 3 | ENG01 | Obtain policy-on engine per-op profile (cold/document prefill, decode) without profile_ops startup OOM | Yes after card-free harness repair |
| 4 | ENG01 | Shared 1/2/4/6/8-stream stage scaling and 6/8-stream mailbox attribution (absorbs ENG03/VTP54) | Yes |
| 5 | ENG02, FMTP07 | One current-build 1/6-stream MTP depth and acceptance sweep | Yes |
| 6 | ENG04, RHP12 | KV format, context capacity, retained-session baseline and quality at 262K concurrent / 1M single | Yes |
| 7 | RHP09 | First-cold-after-doc adaptation A/B, then cost-aware solver only if measured path improves | Replay no, A/B yes |
| 8 | RHP01 | Final histogram coverage and tail/MTP parity on matched admitted passes; retain current live collector | Card-free no, coverage A/B yes |

**Not queued:** RHP10 thrash root-cause and 1M tail matrix; RHP11 live-migration build; TK01/TK02/TK04 bit-identical improvements; TK03 rejected experiment; HL04 low-benefit CPU combine push.

## Tail sizes and combine: actual evidence and safe decisions

The layout table in engines/radiance/layouts.toml records XTX budgets of 22528 MiB each. Budget values below are helper residency, not whole-card VRAM. RAD23 is the old baseline and RAD46 reports later build-sensitive quality changes. No universal tail optimum was demonstrated.

| Layout/arm | Tail MiB; combine | KLD evidence | Speed evidence | Verdict |
| --- | --- | --- | --- | --- |
| flashnext-2xtx | 0; off | RAD23 two-XTX mean 0.05518, p99.9 1.642 | Natural 25/14/72K prefill 3297/3053/2998 tok/s, old same-build sweep | Old short-prompt baseline |
| flashnext-2xtx-combine | 0; CPU combine | RAD18/RAD23 combine gate; not new current pin | RAD23 combine +7.6/+6.3/+1.5/-0.5% at increasing natural lengths | Earlier fastest short-prompt configuration, not universal |
| flashnext-2xtx-rdna2-tail | 2048; off | RAD23 2G mean 0.05555, p99.9 1.752: clean pass | Natural 25/14/72K 3094/2819/2941 tok/s; ~1.7 GiB engine pool freed; tail-sweep run | Conservative named 2G tail; capacity trade |
| experimental 4G | 4096; off | RAD46 v1.17.0 p99.9 3.478 vs 2.067: **FAIL +1.41**, two repeats identical (tail4g-kld-117) | RAD23 context sweep at 34/147/332/663K: prefill 2951/2870/1950/1259, decode 127/95/97/70 | Measured speed but NOT qualified on current-build gate; not optimal |
| experimental 6G | 6144; off | RAD23 p99.9 2.414 vs 1.642: **FAIL +0.77** | Old natural 25/14/72K 2084/2845/2804; RHP10 1M experiment at 362K/710K 2572/2169 | Not qualified for default |
| experimental 8G | 8192; off | Tail-sweep-kld ran, but no documented accepted current gate | tail-sweep engine short decode 109.36 tok/s vs 2G 113.08 and 4G 121.24 (two reps, acceptance confounding) | Measured, no demonstrated winner |
| flashnext-2xtx-rdna2-tail-combine | 2048; CPU combine | **2G off KLD is NOT evidence of 2G+combine parity** | RAD23 4G+combine early comparison showed no win over no-tail CPU combine; rad23-combine-layout exists | No isolated current-build 2G combine quality+speed qualification established |
| flashnext-4gpu | 14336; CPU combine | RAD23 old pass +0.43 p99.9; RAD46 v1.16.0 pass -0.13; **v1.17.0 FAIL +0.94** (3.003 vs 2.067). Position 117 is an engine/helper rounding-sensitive token, not proved tail-only (RAD49) | Old 8-session ~1.04M fill 2369 vs 1353 tok/s no tail (+75%). RHP10 710K prefill 2307 vs 1244 and host-to-GPU 613 vs 1392 GiB, decode broadly KV-bound | Best tested very-long-prefill/capacity result in RHP10, but not unconditional quality-qualified |

**Measured versus missing:** RHP10 already tested 0/3/6/14 GiB at actual 361,979 and 709,649-token positions at the 1M setting, one run per arm. Do not rerun that matrix. A *matched current-build factorial* of 2G/4G/14G each both combine on/off, with live-policy stable quality and speed, was **not established**; neither was a 2G+combine gate that can be substituted from the 2G off run. The 4G gate **was** measured (failed), so it must not be called never tested. Tail latency and fitted/static heat differences affect comparisons. Treat RAD23 old pass and RAD46 newer failure as distinct build-reference results, not a contradiction to erase.

Sources: docs/planning/active/patching-radiance-rdna3/RAD23.md and RAD46.md; docs/planning/completed/patching-radiance-heat-placement/RHP10.md; engines/radiance/layouts.toml; ${BC_WORK_ROOT}/runs/tail-sweep, tail-sweep-kld, tail4g-kld-117, tail14g-kld-116, tail14g-kld-117, rhp10-tails3, rad23-combine-layout, and HL04 lane-trace results.

## Per-item status and exact next steps


### Heat placement (RHP)

| ID | Title | File state | Evidence verdict | Evidence path and finding | Exact next action |
| --- | --- | --- | --- | --- | --- |
| [RHP01](../../planning/completed/patching-radiance-heat-placement/RHP01.md) | Prove complete asynchronous Radiance routing evidence under long prefill | pending | partly; progress-stale | RHP01: 3696/3696 prefill credited, zero overwrites at chunk 2048; rank 0 only | Test 4096/8192 chunks, verification batch and host run-ahead; close only if coverage acceptance passes |
| [RHP02](../../planning/completed/patching-radiance-heat-placement/RHP02.md) | Single Radiance heat observation feed to libr3moe; remove duplicate route collection | deprecated | historical; residual transferred | PRs #500/#502 pinned histogram is interim, not the single shared feed |Do not revive observer; RHP01 retains live collector|
| [RHP03](../../planning/completed/patching-radiance-heat-placement/RHP03.md) | Extend Radiance telemetry and persist one placement snapshot, not a heat database | superseded | historical; residual transferred | RHP03 epoch-journal design; policy logs are not full snapshots |RHP01/11/16 coverage, snapshot and policy state|
| [RHP04](../../planning/completed/patching-radiance-heat-placement/RHP04.md) | Placement policy: stage 1 heat/bottleneck balancing, stage 3 calibrated critical-path solver | superseded | historical; residual transferred | #597 live target-map policy and policy-live-8 A/B; stage 3 not built |RHP09 costs and policy|
| [RHP05](../../planning/completed/patching-radiance-heat-placement/RHP05.md) | Request-count or timed heat reevaluation with restart-safe ownership activation | superseded | superseded | #501 drift watch retained; restart activation discarded | Do not rebuild restart activation; reuse trigger in RHP09 |
| [RHP06](../../planning/completed/patching-radiance-heat-placement/RHP06.md) | Stage 1: live helper expert migration - slot manager, async host->VRAM upload, retirement | superseded | historical; residual transferred | #542/#557/#558/#572 live moves and #733 paced 131 swaps with passing KLD |RHP11 mechanics; RHP12 strict failed latency gate|
| [RHP07](../../planning/completed/patching-radiance-heat-placement/RHP07.md) | Placement controls: decay, hysteresis and change budgets (stage 1), then adaptive refinement (stage 5) | superseded | historical; residual transferred | #597/#693/#708 controls and calibration-backed values; adaptation remains |RHP09 costs and controls|
| [RHP08](../../planning/completed/patching-radiance-heat-placement/RHP08.md) | Runtime tail-heat collector | superseded | parity transferred to RHP01 | #807 and HL04 trace show tail routes; no shared feed parity proof | RHP01 owns exact matched-domain tail/MTP parity; RHP08 is historical |
| [RHP09](../../planning/completed/patching-radiance-heat-placement/RHP09.md) | Topology discovery, critical-path cost model, calibration and adaptive policy | pending | partly; progress-stale | RHP16 shipped derived policy settings; topology-cache and cost model unproven | Benchmark keyed costs, replay/shadow policy and retain RHP16 gates; no automatic movement before approval |
| [RHP10](../../planning/completed/patching-radiance-heat-placement/RHP10.md) | Long-context thrash experiment | completed | done | #512/#613/#807; RHP10 0/3/6/14 GiB 362K/710K matrix, retained thrash fixed | None; preserve results as RHP12 retained-session cohort |
| [RHP11](../../planning/completed/patching-radiance-heat-placement/RHP11.md) | Live expert migration: epoch safety, residency and supported-layout qualification | pending | partly | #542/#557/#558/#572 epoch protocol and forced real moves; #733 tests | Cite complete RHP12 timing/quality gate before closure; no new slice G |
| [RHP12](../../planning/completed/patching-radiance-heat-placement/RHP12.md) | Every stage: per-layout baselines and the no-regression gate (return to a known layout without degradation) | pending | partly; progress-stale | RHP12 retained-session failure; rhp16-prod-ab2 has paired variants | Record per-layout baselines including KV retention, fresh/return state and resource gate |
| [RHP13](../../planning/completed/patching-radiance-heat-placement/RHP13.md) | Stage 4: one allocator for engine, host and helper residency (managed radiance core/place patch) | deferred | historical; residual transferred | RHP10 loan and retained-KV issue; RSC03 budget plan |Reopen only on measured need after helper-only qualification|
| [RHP14](../../planning/completed/patching-radiance-heat-placement/RHP14.md) | Parked: overlap helper round trips across MoE layers (cut fixed per-layer latency on short steps) | deferred | parked | RHP14 cross-layer overlap proposal, no measurements | Reopen only on ENG01 measured exposed opportunity (absorbs VTP54) and relevant RHP11/RHP12 gates |
| [RHP15](../../planning/completed/patching-radiance-heat-placement/RHP15.md) | Admission covers media encoder passes (encoder-only passes need no remote MoE ticket) | pending | open | RHP15 media encoder admission gap | Card-free media-only ticket tests, then card-backed admission check |
| [RHP16](../../planning/completed/patching-radiance-heat-placement/RHP16.md) | Calibrate live-placement observability and move triggers from measured quantities (no hand-picked policy constants) | superseded | historical; transferred | #620/#621/#666/#693/#708 derived policy; rhp16-prod-ab2 evidence | RHP09 owns remaining gates |
| [RHP17](../../planning/completed/patching-radiance-heat-placement/RHP17.md) | Device-speed and phase-aware expert placement: minimise each layer's slowest-device finish time (offline simulation first) | deprecated | deprecated | #806 closed offline device-speed simulation; successor RHP04/RHP09 | No rerun of rejected simulator |
| [RHP18](../../planning/completed/patching-radiance-heat-placement/RHP18.md) | Live placement observability: the manifest, the launcher and the helper say whether the policy is on, why not, and what a calibration is waiting for | completed | historical | #798/#802/#804 observability and policy-off reasons; #790 invalidated calibration key | Delivered observability; RHP11/16 retain per-layout state acceptance |
| [RHP19](../../planning/completed/patching-radiance-heat-placement/RHP19.md) | Calibration that always terminates with a usable record: bounded loop, periodic waiting report, and a deliberate tail-lane move to measure the tail-lane quantities | completed | historical | #801 newline fixed; ~30-minute run had COMPLETE record | Delivered bounded calibration; RSC27 owns first normal start |
| [RHP20](../../planning/completed/patching-radiance-heat-placement/RHP20.md) | Live expert swapping and its observability verified on every card type and layout (gfx1201, gfx1100, gfx1030; head, tail, TP and engine-resident placement) | superseded | historical; residual transferred | #805 blocks incompatible arrangements; last-helper tail assumption still flawed |RHP11/12/16 supported-cell acceptance|
| [RHP21](../../planning/completed/patching-radiance-heat-placement/RHP21.md) | First cold prompt after a documents-only period: shorten the live policy's adaptation lag | superseded | historical; residual transferred | RHP21; RHP16 policy-on doc-to-cold experiments |RHP09 cold adaptation|
| [RHP22](../../planning/completed/patching-radiance-heat-placement/RHP22.md) | Live placement quality disposition: the forced-churn KL p99 breach (+0.234 against +0.2) | completed | historical | policy-kld forced-churn p99 increase +0.234 vs gate +0.2 | Recorded FAIL, no waiver; remaining quality under RHP09/12 |

### Engine profiling and scaling (ENG)

| ID | Title | File state | Evidence verdict | Evidence path and finding | Exact next action |
| --- | --- | --- | --- | --- | --- |
| [ENG01](../../planning/completed/tuning-radiance-engine/ENG01.md) | R9700 engine per-op attribution with the live policy on: prefill (document, cold) and decode, with an unprofiled reference | pending | open | engine-profile-policy-on attempt did not deliver per-op attribution | Profile policy-on cold/doc prefill and decode without profile_ops startup OOM; control |
| [ENG02](../../planning/completed/tuning-radiance-engine/ENG02.md) | Current-build MTP depth and acceptance sweep on flashnext-4gpu | pending | open | ENG02 prior MTP evidence is not a current-build depth sweep | Matched 1/6-stream MTP depth/acceptance A/B; share FMTP07 evidence |
| [ENG03](../../planning/completed/tuning-radiance-engine/ENG03.md) | Multi-stream decode scaling decomposition: matched 1/2/4/6/8-stream runs with work per step | superseded | transferred | Prior 1/6-stream rates have no stage scaling decomposition | ENG01 owns matched scaling and fix go/no-go |
| [ENG04](../../planning/completed/tuning-radiance-engine/ENG04.md) | KV format and context-capacity matrix on the current build: fp8 / fp8_v4 / k6_v4, 262K concurrency, single-session 1M | pending | open | ENG04; QFN old llama.cpp memory ceilings not Radiance | Current-build fp8/fp8_v4/k6_v4 KV quality/capacity/speed at 262K/1M |

### Tail kernels (TK)

| ID | Title | File state | Evidence verdict | Evidence path and finding | Exact next action |
| --- | --- | --- | --- | --- | --- |
| [TK01](../../planning/completed/tuning-radiance-tail-kernel/TK01.md) | RX 6900 XT tail quad kernel: register-permute W4 decoder instead of the LDS table (bit-identical) | completed | done | #794; tk01-e2e-ab and tk01-replay-hash: exact and combined GEMM -9% | None; merged W4 register decoder |
| [TK02](../../planning/completed/tuning-radiance-tail-kernel/TK02.md) | RX 6900 XT tail quad kernel: fold the quad DPP broadcasts into v_add_f32_dpp (bit-identical) | completed | done | #794; rad49-tail-quadopt; exact DPP-add reduction | None; merged together with TK01 |
| [TK03](../../planning/completed/tuning-radiance-tail-kernel/TK03.md) | RX 6900 XT tail quad kernel: occupancy-specialised row batches and no padded-row work | deprecated | done no-go | tk03-split: 40 captures match; 1.7% kernel improvement below 5% bar | Do not integrate marginal split experiment |
| [TK04](../../planning/completed/tuning-radiance-tail-kernel/TK04.md) | RX 6900 XT tail quad kernel: stage each activation row once per expert, not once per N-tile CTA | completed | done | #797; tk04-bypass and 40 captures; packed E4M3 widening -5.7% GEMM | None; N64 branch rejected by 0.8 ms go gate |
| [TK05](../../planning/completed/tuning-radiance-tail-kernel/TK05.md) | Experimental branch: INT8 dot4 tail kernel (W4NL codebook as int8, activations re-quantised) under its own quality gate | deferred | exact no-go; lossy unqualified | TK05 exact INT8 two-pass cost no gain, lossy gate headroom absent | Reopen offline study only after RAD46/RAD08 and measured exposure |

### Host links (HL)

| ID | Title | File state | Evidence verdict | Evidence path and finding | Exact next action |
| --- | --- | --- | --- | --- | --- |
| [HL01](../../planning/completed/run-radiance-host-link/HL01.md) | Diagnose primary PEG-half GPU host-transfer contention | completed | verified slot-swap 2026-11-13 | Matching PCIe/IOMMU; before/after XTX card swap and partial-population matrix; ~400 us TP3 reduce skew | Diagnosis closed; HL02 owns transfer-method mitigation |
| [HL02](../../planning/completed/run-radiance-host-link/HL02.md) | Shared contended host-link matrix: non-coherent mailbox, true CPU push to one/all, R9700 qualification | pending | new gates untested | HL01 swap diagnosis, RAD40 physics, RAD50 DMA-BUF serial/live receipts | Gate A non-coherent; Gate B simultaneous 320 KiB–10 MiB CPU push; Gate C GPU-live safety, then VTP38 handoff |
| [HL03](../../planning/completed/run-radiance-host-link/HL03.md) | CPU-push the helpers' activation copies instead of each helper pulling them (prefill activation round) | deferred | conditional research | HL03 design, depends on HL02 | Reopen after HL02/RAD50 safety and exposed benefit |
| [HL04](../../planning/completed/run-radiance-host-link/HL04.md) | Prefill-only CPU-combine push into R9700 VRAM: is the combine on the flashnext-4gpu critical path? | completed | done no-go | hl04-combine-trace: combine ~0.1-0.2 ms exposed, doc steps engine-bound | No R9700 BAR push integration until >0.3 ms exposed |
| [HL05](../../planning/completed/run-radiance-host-link/HL05.md) | Host-memory all-reduce via CPU relay push for tensor-parallel layouts (27B on two XTX) | deferred | conditional research | HL05 TP all-reduce relay design; TP performance open | Reopen after HL02/RAD50 and actual TP2 benefit |

### Workspace lifecycle (WSL)

| ID | Title | File state | Evidence verdict | Evidence path and finding | Exact next action |
| --- | --- | --- | --- | --- | --- |
| [WSL01](../../planning/completed/run-workspace-lifecycle/WSL01.md) | Standard work-root layout and one run-directory template | pending | partly; progress-stale | #311 workspace.py/run_manifest.py foundation; producers not all migrated | Migrate producer run manifests incrementally |
| [WSL02](../../planning/completed/run-workspace-lifecycle/WSL02.md) | Harvest: extract what we keep, then mark the raw output expendable | pending | open | WSL02 harvest spec and evidence standards | Implement validated harvest of stream, acceptance and profiling data |
| [WSL03](../../planning/completed/run-workspace-lifecycle/WSL03.md) | Retention and managed cleanup (`bigcherry clean`, dry run first) | pending | partly; progress-stale | #311 clean dry-run skeleton; quarantine/apply not accepted | Lease-safe quarantine after WSL02 |
| [WSL04](../../planning/completed/run-workspace-lifecycle/WSL04.md) | Build and source cache GC keyed by plan id | superseded | transferred to WSL09 | WSL09 owns build-GC continuation | Preserve keyed and lease-safe cache retention |
| [WSL05](../../planning/completed/run-workspace-lifecycle/WSL05.md) | Experiment templates: config, launcher, analysis and evidence in one pattern | superseded | transferred to WSL01 | WSL01 owns the single run-new/template creation path; historical WSL05 requirements retained | Validate ab/accept/stream/replay/capture templates under WSL01; coordinate MEN20/MEN21 retirement |
| [WSL06](../../planning/completed/run-workspace-lifecycle/WSL06.md) | Adopt and clear the legacy work roots on dev | deprecated | deprecated | WSL06 legacy-root plan in terminal completed tree | No deletion or re-run |
| [WSL07](../../planning/completed/run-workspace-lifecycle/WSL07.md) | Lab worktree hygiene: lint ad-hoc worktrees in lab scripts; slice status/prune see lab-host worktrees | pending | partly; progress-stale | Slice status/prune present; lab lint not independently accepted | Confirm lab-worktree lint and remote-host inventory |
| [WSL08](../../planning/completed/run-workspace-lifecycle/WSL08.md) | The gpu lease covers the lifetime of the serving processes a launcher detaches | pending | open | WSL08; RSC11 serving supervisor skeleton being built | Card-free lease-held-through-process-exit tests then production acceptance |

### Related Radiance items (RAD)

| ID | Title | File state | Evidence verdict | Evidence path and finding | Exact next action |
| --- | --- | --- | --- | --- | --- |
| [RAD23](../../planning/completed/patching-radiance-rdna3/RAD23.md) | moe-remote: helper count and topology as runtime values (no fixed 2), selectable combine methods | pending | partly; progress-stale | RAD23 tail topology/KLD/bench; layouts.toml; no auto/GPU-combine proof | Split delivered N-helper/CPU combine from still-open selectable auto/GPU modes |
| [RAD08](../../planning/completed/patching-radiance-rdna3/RAD08.md) | Native numerical quality and reference sensitivity | pending | partly | [RAD39](../../planning/completed/patching-radiance-rdna3/RAD39.md) superseded; native JSON delivered, role joins and sensitivity open | Preserve fixed verdicts including RHP22 FAIL; qualify shared methodology |
| [RAD46](../../planning/completed/patching-radiance-rdna3/RAD46.md) | RDNA2 tail helper degrades Flash-Next tail quality: KLD p99.9 +1.17 over the two-XTX helpers on 2.3% of routes | pending | partly; progress-stale | RAD46 tail p99.9 v1.16 pass, v1.17 4G/14G fail | Investigate numerical outliers and disposition current-build tail gate |
| [RAD49](../../planning/completed/patching-radiance-rdna3/RAD49.md) | flashnext-tp2xtx: dense/attention TP2 on the XTX pair, R9700 + RX 6900 XT hold the experts (Strata-informed) | superseded | historical measured no-go; context caveat | #770/#771/#777/#794/#797 TP and fused helper slices; original raw paths not located | ENG01/RAD43/VTP37/RAD23/RHP09/VTP55 own residuals; no default change |

### Serving budget (RSC)

| ID | Title | File state | Evidence verdict | Evidence path and finding | Exact next action |
| --- | --- | --- | --- | --- | --- |
| [RSC03](../../planning/completed/run-serving-configuration/RSC03.md) | One derived start-up resource plan: host RAM, pinned memory and VRAM budgeted together | in_progress | partly | RSC03 derived host memory budget PR #821 pending CI fixes | Finish no-literal budget derivation with v1 compatibility |

### Flash-Next MTP (FMTP)

| ID | Title | File state | Evidence verdict | Evidence path and finding | Exact next action |
| --- | --- | --- | --- | --- | --- |
| [FMTP07](../../planning/completed/patching-flash-next-mtp-pipeline/FMTP07.md) | Qualify Flash-Next MTP verification overlap on the AMD deployment topology | pending | open | FMTP07 MTP pipeline plan | Run one current-build MTP acceptance sweep shared with ENG02 |

## Adjacent Flash-Next plans in other run groups

These are **llama.cpp/GGUF experiments or release workflow items**, not evidence of performance on Radiance's gfx1201-engine/remote-MoE layout. File states are unchanged; several items have measurements but lack complete acceptance.

| ID | Title | State in file | Evidence verdict / source | Exact next action |
| --- | --- | --- | --- | --- |
| [QFN01](../../planning/completed/run-qwen-flash-next/QFN01.md) | GGUF Flash-Next layout, MTP and ngram speculation | pending | **Partly, progress-stale**: item records 192K + MTP and short-context 48-50 tok/s decode on llama.cpp, not Radiance | Separate GGUF results from Radiance layout decision; validate only outstanding GGUF criteria if backend remains supported |
| [QFN02](../../planning/completed/run-qwen-flash-next/QFN02.md) | Frequency-aware expert split in llama.cpp | pending | **Open, not equivalent to RHP11**: no llama.cpp expert-split runtime acceptance | Decide if backend-specific expert-split work remains in scope; if yes, require oracle, speed and VRAM gate |
| [QFN03](../../planning/completed/run-qwen-flash-next/QFN03.md) | GGUF compute-buffer/KV fit | pending | **Partly**: 192K HIP graph-instance OOM addressed by 1302 eviction, not proof of all proposed savings | Prove remaining GGUF capacity/headroom only on its backend; do not use as Radiance KV ceiling |
| [QFN04](../../planning/completed/run-qwen-flash-next/QFN04.md) | GGUF 248K prefill collapse | pending | **Root cause diagnosed, closure metadata stale**: R9700 within ~150 MiB VRAM caused paging; v2 240K ceiling (QFN04 Notes). Acceptance Criteria empty | Write explicit acceptance and complete ag-planning disposition, not a redundant collapse rerun |
| [MEN17](../../planning/completed/run-multi-engine/MEN17.md) | Independent release acceptance, including [MEN26](../../planning/completed/run-multi-engine/MEN26.md) residual | pending | Production migration delivered; old two-XTX KLD historical; RAD46 tail gate distinct | Verify exact candidate patch evidence, release/lab composition and missing matched acceptance; no repeat of obsolete manifest gates |

Other tuning-hip-autotune (e.g. THA32) and run-xtx27-prefill items target a different llama.cpp kernel or dense 27B model, not the Radiance four-GPU Flash-Next benchmark queue.

## Ledger and source boundaries

- Git history shows #542/#557/#558/#572 live move implementation, #597 policy, #620/#621/#666/#693/#708 calibrated derivations, #790 key invalidation, #798/#801/#802/#804/#805 observability gates, #512/#613/#807 context closure, #794/#797 kernel wins, #795 link tool and #806 dispositions. See docs/releases/CURRENT_RELEASE_LEDGER.ndjson and the plan items for acceptance, not just commit titles.
- docs/reference/FINDINGS.md holds general guidance, but detailed tail and live placement outcomes live in RAD23, RAD46, RHP10, RHP16, TK01-05 and HL01-04 plus retained run result files, which this audit checked.
- QFP/QFN llama.cpp bring-up and XDP dense 27B are separate workloads; do not treat their KV ceilings or throughput as Flash-Next Radiance measurements. RSC03 and FMTP07 are included as direct dependencies.
- Ag-planning state transitions and review closures require the planning MCP tool and proof of each Validation and Acceptance Criteria; the manual audit deliberately **does not fabricate state changes**. An ag-ledger change event must include plan-item-ids.
