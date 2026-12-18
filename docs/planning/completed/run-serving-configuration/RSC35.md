---
id: RSC35
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-12-04T06:22:51.347579+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Temporary Qwen4-35B-A3B RAD conversion bridge pending upstream support

## Description

Owner requests temporary production support until equivalent upstream support arrives. Integrate fork zihaomu/radiance abfa948e122ba231b55059159cbeeb9f1b14fad2 on exact pin fe12b49a, using opt-in patches and native extensions. INT8 preferred, not fork IQR-V4. Promote only after normal production gates; retire patch after upstream parity.

## Steps

A Verify official pinned checkpoint, metadata, tokenizer and tensor mappings. B Add narrow opt-in importer alias and INT8 recipe; test patch, unchanged Flash-Next, unsupported geometry. C Plan-only with verified shards, matched converter, explicit compatibility tokenizer/template, BF16 KV and small context. D Convert candidate, validate complete weight mapping, tokenizer, RAD metadata and BF16 reference parity before serving. E Compare upstream native when available; reconvert rather than assume bridge RAD compatibility.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Patch anchors against pinned Radiance 2.4.1; host regression; plan-only receipt; leased TP1/TP2 actual kernel and reference tests. GQA8 sparse, MTP, vision and compressed KV independently qualify; no NVFP4 KV dependency.

## Effort & Risk



## Standards



## Acceptance Criteria

Candidate converter passes full checkpoint mapping, tokenizer tests, numerical inference and Flash-Next regression before any promotion. Upstream supersession requires repeat of gates and explicit retirement of bridge. Missing or unsupported rows remain blocked.

## Notes

Revision 849378c8db0d4537b7c6731738147378729d8920; no RUM19 legacy helper changes; RSC34 remains historical Qwen3.6 scope.

Fork importer, compatibility tokenizer, eight H256 GQA8 page4 RDNA4 rows, kernel and tests, calibration and IQR-V4 reference imported exactly in rad0097. All 12 files byte-identical to fork on pristine base and idempotent on prior BC composed source. R9700 TP1 BF16/i8 first; XTX GQA8 page4 requires actual native provider coverage, not assumed from RDNA4. FP8 host PLE scale 0.005126953125 from Qwen4 FP8 release via fork, verify on our revision 849378c8 vs fork c06f0c19. Rotated INT8 group128 trunk/shared/routed; BF16 HC/indexer/router/vision. Test with same token IDs and chat protocol literal handling. No packed/NVFP4 guard changes. Existing RUM19 owns remote helper.

2026-12-04 follow-up: fork and pinned checkpoint HF manifest comparison shows only README.md differs (all weights/config/tokenizer identical). Full patch-lint passes via existing AUDiaGentic environment; declared both kernel units, exact temporary upstream macro exceptions, and shared unit ownership. No GPU build or conversion while active measurement lease. Candidate build and conversion staged in isolated work root; no production publish without leased parity, native provider and regression gates.

RSC35 qualification prep (separate stacked branch to preserve converter job commit): experiments/radiance/RSC35-qwen4-qualification contains two unpublished text-only native YAML candidates, eight-row selftest runner, ten-document smoke corpus, analytical per-rank capacity calculator, ordered quality/host retention/long-context/native helper gates, and card-free tests. libr3 native rewrite passed against patched prior composed source. YAML syntax/JSONL, Python and 2 offline tests pass. TP2 BF16 index replicated assumption gives INT8 11,600 B/token and 34.57 GiB paged pool for 8x400K before runtime overhead. No actual model admission or GPU qualification yet. RUM19/RUM14/RUM17 still own native helper cutover.

2026-12-04 20:29 AEDT: all 33 checkpoint shards verified; 1,466 tensors match checkpoint index, 20,992 routed projections. Compose gate 1 and 112 host/device syntax checks passed on gfx1201 and gfx1100 (no codegen or device qualification). New plan_gate.py tests exact group128 rotated INT8 expert encoding and full paired BF16/i8 source plans; three offline tests pass. Shared MoeQ::probe already handles expert_i8; no additional wiring solely for that flag. Supersession checklist in qualification README: matched upstream revision, reconvert if required, repeat all gates, then retire only temporary bridge membership. Build still held by 27B lease.

Qwen4 MTP+helpers follow-up: analytical TP2 8x400K with spec3 and page slack requires INT8 38.52 GiB live KV+state (19.26/rank), 31.23047 GiB routed weights incl MTP before offload; hypothetical I6R 30.13/I4R 21.74 GiB KV+state, not qualified. Existing heat-invert tool now accepts exact 256 experts / 41 active layers with padding, digest and refusal tests; no live heat fabricated. GQA8 lower-bit source audit in qualification README: i4r/i6r native page4 body exists, register exact rows in separate opt-in patch; packed RAD_KVQ require explicit instantiations and probe/admission guards, never widen alone. 6 offline tests passed. Existing 27B lease blocks build/conversion and actual native helper and MTP execution.

2026-12-04 owner direction: throughput-first; keep core/attention/GDN/MTP and hot routed shards on TP2 XTX, offload remaining experts R9700 first then optional 6900 XT, reduce INT8 KV context/concurrency to measured remaining room; 8x400K stretch only. Native helper selector sorts ascending, so Qwen4 blocked templates now use validated cold-first raw heat; legacy hot-first default unchanged. Added equal-share roundrobin two-helper blocked control, fit_context.py per-rank limiting room with MTP/state and configurable 512 MiB/rank reserve; generates context/concurrency-only YAML via existing arm_yaml from operator-provided receipt. audit_placement.py validates complete 41x256 owner/residency export with both TP shards for XTX and route coverage vs hottest same-count ideal. 9 offline tests and all three blocked YAML syntax pass. No actual heat/residency/measurement receipt, native admission or serving proof; lower-bit KV optional. RUM19 helper gate unchanged; 27B lease blocks build/conversion.

2026-12-04 cross-branch adoption review: F3 #2189 merged main d3ab00c9a into Qwen4 native expert branch and 20483 route checks rerun against identical merged headers. Adopt active matched-worker CMake/core, F3a ownership latch and gather-tail fixes only after owner ships; RUM17 #2193 remains legacy strict refusal, use actual native F4 declaration for Qwen4. RCS29 libhalo i8a8h group128 native expert candidate, H256 GQA8 page16 not page4; libr3d IQR specialized 512/top10/K2560 not Qwen4. Use RCS23/27 native overlay lifecycle for any winning missing row; no private dlsym, duplicate selector or full provider migration. rad0097 converter pinned; consider splitting narrow GQA8 overlay after matched standalone hook evidence, keep importer alias/tokenizer minimum, native quantizer unchanged. RUM23 optional packed KV audit reused. See qualification README, no production change or WIP branch cherry-pick.

Consolidated integration branch chatgpt/qwen4-native-integration off qualification 209cb58bd, merged expert 043052ff4 (main d3ab00c9a), RDNA2 e5c23506d and CI-passing F2s gather #2195 c77d14f3d, preserving canonical completed RV9815 and imported tail review as evidence. Combined existing rad0092/93/94+97 source composition passes after minimal diagnostic CMake registration append for F1C; 5 patch tests+5 subtests, 9 qualification tests, 3 gather/bridge tests, 20483 routes, 6676 selected host checks against prior matched archive. RCS27 unit_harness plan both architectures refuses existing iqr_gemm_m64 origin ambiguity; resolve with owner rather than bypass. RUM17 #2193 build failed and unfinished worker/latch not imported. No actual native helper runtime or overlay implementation, queued converter worktree unchanged.

RUM16 alignment: Delivery A RUM14 selected loader + RUM19 shared native worker/owner + RUM17 F4 actual graph, then F5 review before leased qualification; Qwen4 consumes this work, not new baseline or duplicate executor. H3 W4/H4a existing IQ8R preservation first; Qwen4 model-specific cells and MTP/page4 under RSC35. Native RUM19 Arena/Ledger exercised at Qwen4 shape: 24024 host checks pass, including TP2 retirement, delayed scope, M129 split, draft ordinals and cross-rank fault/revoked reader; no device proof. Native owner plan/plan_cache_store_owned/decode_engine_rank_demand and sealed YAML/rank BDF admission authoritative (RUM16-S/RSC29); fit_context/capacity only proposals, claimable_bytes-fixed_bytes is not free KV. RUM20 B provider changes after A unless exact missing winning row; RUM21 C independent; RUM23 optional KV formats. rad0097 importer alias/tokenizer and GQA8 page4 temporary managed bridge; evaluate narrow public rad_add_plugin row overlay with native hooks and RCS27 before removing hunks. No private SDK/parallel parser/loader/selector. Current integration base incorporates merged #2193/#2194/#2195; existing merge gates and pinned conversion preserved.

Maintain reciprocal native migration handoffs: RUM16 classifies every new delta by public native reuse/provider/minimal generic core seam/temporary importer; RUM20 active owner for former RSC29 plan/placement contraction; RUM21 owns C component pattern (merged #2187 scheduling, now main bb3e5775a / 2041.17.1), RCS27 exact affected row catalogue and origin ambiguity repair, RCS29 provider/overlay retirement, RUM23 optional KV, RSC31 host KV follow-ons. Do not reopen superseded/completed RSC29/RCS23/RSC30 or create a new umbrella. Next concrete implementation: preserve rad0097 pinned conversion, resolve RCS27 origin refusal and prove narrow GQA8 page4 plugin feasibility with public callbacks and actual source/ABI; if unsupported keep minimal managed seam. Record matched row, role, parity, physical capacity and footprint receipts to existing owners for each change. Baseline A unaffected; shared F3 matched worker and F5 remain gating for native helpers, no early GPU beyond authorized F2s. No model-specific legacy executor, allocator or tuning registry.

Owner correction 2026-12-04: supersedes the earlier 8x400K stretch target and equal-share cap. Eight active engine streams share the maximum native KV pool left after core and hot expert residency; no fixed per-stream reservation. Interpret 8/8 as eight agents/eight active streams with 1,000,000-token authored per-stream cap, and 16/8 as sixteen agents sharing eight active streams with 500,000-token cap. max-num-seqs remains 8 in both serving arms; actual agent queue scheduling is separate. Native measured carved capacity and rad0074 remain authoritative; one stream may consume available pool up to its cap, subject to actual admission and other live contexts. fit_context.py corrected to estimate shared pool from limiting rank and separate equal-share illustration from authored cap; never lower max-model-len to an equal division. 9 offline qualification tests pass. Existing small smoke arms remain unchanged. Historical 8x400K calculations are stress illustrations only. No actual measured capacity or production launch asserted.

Reapply review: shared sidecar is merged #2189/#2194. rad0097 is temporary until an upstream release tag contains Qwen4; SUMMARY.md lists exact edited/added files and eight rows. Archive superseded bridge unchanged, never delete. Resource policy defaults removed where missing; RESOURCE_AUDIT.md enumerates model/native layout binding decisions. Signed INT8 gfx1030 production availability is independent of unqualified numerical status. Host-only proof does not grant production qualification.

2026-12-05 conversion-only managed build scope implemented independently of runtime: --build-scope converter and explicit repeatable native --converter-plugin kind/target, native CMake codemodel verifies module/output; rad-convert/rad-info and required native modules only, no all/serving/worker components. Identity includes requested targets, selected plugin closure and scope marker, conservative existing input digests retained; exact DSOs hashed/reused/published, diagnostic provenance and runtime consumers refuse. RSC35 example selects qwen4exp_fp8, libquant, libr4d, libavx, libref. Actual checkpoint CPU plan against only these five native plugins exactly matches all 22149 full-bundle declaration rows (same existing build, not new managed cold build). Existing full scope default unchanged; no GPU, no current conversion interruption. See BUILD.md. Fresh managed conversion-only build and elapsed comparison remain acceptance follow-on.

2026-12-05 candidate identity recovered; matched metadata/recipe and 8/8 R9700 native row tests pass. Offline explain fails fractional reserve, passes equivalent fixed reserve. Permanent inspector correction open (RV9817). See [evidence](../../../evidence/2026-12-05-rsc35-native-admission.md). Full inference and production remain unverified.

2026-12-05 diagnostic canary pass: stopped at step 1 per brief. Native runtime build radiance:stock:linux-radiance+qwen4-converter-bridge failed in CMake configuration: RAD_WITH_FFMPEG=ON but libavformat/libavcodec/libavutil/libswscale/libswresample were not found. Build plan 333504db86ae72c15e7aff2a892b252c; no bundle published. Smallest fix is provision FFmpeg development dependencies in build environment, preserve enabled feature, repeat native build. Explain, GPU lease, admission/start and canary not attempted. No code change. Evidence: docs/evidence/2026-12-05-qwen4-diagnostic-canary/README.md. NOT WORKING; full inference remains pending.

2026-12-05 continuation: FFmpeg 6 resolved build configure; detached native build RSC35-canary-b passes, build plan 70aa5c3d4d09fac4a1c5f81dd2b38d14, source slice 9e120be73d03408da0dc79da9167e165. Original fractional-reserve diagnostic explain passes (exit 0). R9700-only leased serve stopped before declaration/admission: owner exit 2, no --configs or BIGCHERRY_CONFIGS and executable is not a verified release prefix. Smallest invocation correction: supply --configs experiments/radiance/RSC35-qwen4-qualification. No engine or inference started, stop exit 0, lease released. Stop-at-first-failure gate observed; NOT WORKING. Code 0/0. Evidence: docs/evidence/2026-12-05-qwen4-diagnostic-canary/README.md. Installed current became 2041.19.4, unchanged by this pass; experiment build uses this branch's 2041.19.3 base. Follow-up must reconcile serving composition before measuring admission; no MemFree workaround applied.

2026-12-05 continuation C WORKING: merged origin/main including 2041.19.4. Detached native experiment build RSC35-canary-c PASS (22.86 s), plan 3f4b61aa33ac177477ad34d52331399f, source 9e120be73d03408da0dc79da9167e165; explain PASS. R9700-only leased native start with explicit --configs and original r9700.yaml passed measured admission, running at 42.718 s; temperature-0 prompts returned Paris, 2 apples, coherent photosynthesis sentence. Peak sampled process-family RSS 60,120,006,656 B, VRAM 33,959,428,096 B. Stop/owner exits 0, lease free. No page-cache workaround or source change. First answer truncated at max_tokens96, remaining two finish normally. Diagnostic only; no BF16 numerical comparison or TP2/MTP/helper/production qualification. Evidence docs/evidence/2026-12-05-qwen4-diagnostic-canary/README.md. Local commit only, no push.

2026-12-05 XTX TP2 canary WORKING: reused unchanged diagnostic experiment composition on fresh main 28db53527, source9e120be73d03408da0dc79da9167e165 / plan3f4b61aa33ac177477ad34d52331399f. Original 2xtx.yaml and 2xtx-mtp-i8.yaml offline explain and leased measured starts pass. Native planner remeasures host pool20480 to33975 MiB. Running46.658s /40.488s; peak sampled RSS96229613568/96293019648 B, VRAM18553954304/19113664512 B per card. Three coherent temperature0 answers per run; Paris truncated at96 tokens. MTP87/201 drafts accepted (43.28%); sunlight exact match, France/apples wording differs with same meaning. Stop/owner exits0 and leases free. No config/code change, helper/long-context/BF16 reference or production qualification. Evidence docs/evidence/2026-12-05-qwen4-xtx-canary/README.md. Local commit only; no push.

2026-12-05 pass30 native-helper-formats: NOT READY; production format dispatch was not implemented (code +0/-0), W4NL64/block-FP8 Runner unchanged per lead decision. Qwen4 config and actual RAD agree D2048/F512/E256/top-k8, container41 layers incl MTP; candidate deployment has no helper owner map, so all256 is a boundary declaration, not experts-per-helper geometry. Scratch149-line native IQ8R request adapter (136 lines retained from prior147) borrows scalar-fixture loaded views and stream; host6725 checks and gfx1030/gfx1201 each6726 pass rows1/8/512, zero scalar-gate failures and bit-equal native request outputs across1067008 BF16 cells/backend. Current libr2 built/issued signed-INT8 rows; cached libr4d on gfx1201. Existing F1C projection/gather rounding envelope conditions on native quantized activations; no checkpoint/model-quality or independent silu/Hadamard qualification. Request median32 incl operand/result copies+sync, no mailbox: gfx1030=216.005/426.511/5513.598us; gfx1201=195.950/240.429/2647.383us. Fresh masked worker/mailbox build passes, scoped host56/56, masked core/lab1220 passed19 skipped435 subtests. Both leases released. Actual helper Container rejects IQ8R format0 before loading; rad0002 currently materializes E4M3 and mailbox rejects INT8. Still required: extend existing materialization owner for IQ8R native views, preserve typed INT8 engine/mailbox input, bind dynamic layer/generation views without breaking prequeue/park/drain/completion, then one format dispatch and actual starts. No IQ2/sidecar/selector flag, no production candidate retained. Evidence docs/evidence/RUM19-native-helper-iq8r-formats; findings recorded with RUM19. Local commit only, no push.

Pass34 production IQ8R helper integration: promoted native Ctx/MoeQ executor (139 of prior149 candidate lines retained), uses helper-loaded native code/BF16-scale views via native ResidencyTable and generation bank; common enqueue dispatch preserves W4/FP8 Runner, IQ8R lanes issue after publication. Engine mailbox preserves native rotated signed INT8 pair, no second loader or E4M3 conversion. Both gfx1030/gfx1201 worker harnesses pass D2048/F512/E256/K8, two layers, rows1/8/512; identical cross-device hashes; scalar rel_l2 [0,0,0,0,0,0.00020911818] under existing0.005 join gate, max_abs2 in last case. Native completion and event timing exercised. Host56/56 and masked core/lab1220 passed19 skipped437 subtests. Actual four-GPU experiment-composed startup/canary pending; no serving or model-quality qualification yet. No IQ2 implementation.

Pass34 final READY(partial): production IQ8R integration built and validated. Additional real converted Qwen4 payload test on6900XT loads experts0/1 from actual layers0/40 through existing worker loader; rows1/8/512 all pass scalar join gate, max rel_l2=0.00075475889, max_abs=0.001953125. Full requested four-GPU experiment startup attempted with neutral unmeasured initial heat (not model cold-first data); owner accepts IQ8R and chooses9838 R9700/658 6900XT experts but R9700 lane preparation fails: unrelated installed-release Radiance process holds31.47GiB; lease service shows other session's GPUs0–2 reservation. Owner97, stop0, elapsed4.481659s, no engine running or text canary. All task-started children exited, other actor untouched. Next: uncontested four-GPU lease; repeat measured start and fix/run temperature0 canaries/clean stop; record genuine Qwen4 heat and qualify ownership/residency/MTP/model quality. Preserve pending acceptance; no serving qualification, no push. Evidence docs/evidence/RUM19-native-helper-iq8r-start.
2026-12-05 status: Qwen4-35B serves natively from the experiment-composed bundle (current release plus the converter bridge) with coherent temperature-0 text on the R9700 alone (docs/evidence/2026-12-05-qwen4-diagnostic-canary) and on the XTX pair for TP2 and for MTP with int8 KV (docs/evidence/2026-12-05-qwen4-xtx-canary). Not claimed: BF16 numerical parity, long context, helper targets, production. Helper targets (R9700 and 6900 XT) depend on the native IQ8R helper executor (format-keyed dispatch) and the gfx1030 helper role; the converter bridge stays an experiment until an upstream release carries Qwen4.

## Closure 2026-12-16

Superseded. The bridge existed to run Qwen4-35B-A3B until upstream supported it. The pinned Radiance (2.9.0) now carries the native qwen4exp_fp8 architecture, the community IQR-V4 and IQ8R containers load natively, and shipped configs run them (qwen4-r9700-iq4r, qwen4-r9700-iq4r-ram, qwen4-tp2-xtx-iq4r); IQ8R tp2 measured 13.65 ms/step on 2026-12-16. Nothing of the fork bridge was carried into serving. Remaining IQ8R shipping work is RSC34. Closed without a bridge build; no result claimed.

## Change Log

- 2026-12-04T06:22:51.347579+00:00 (created-by): Created by agent
- 2026-12-04T06:34:48.114747+00:00 (updated-by): Updated: section:description, section:notes
- 2026-12-04T06:44:21.663546+00:00 (updated-by): Updated: section:notes
- 2026-12-04T08:33:25.030342+00:00 (updated-by): Updated: section:notes
- 2026-12-04T09:45:34.214261+00:00 (updated-by): Updated: section:notes
- 2026-12-04T10:57:31.012848+00:00 (updated-by): Updated: section:notes
- 2026-12-04T11:15:10.532394+00:00 (updated-by): Updated: section:notes
- 2026-12-04T11:24:38.387146+00:00 (updated-by): Updated: section:notes
- 2026-12-04T11:36:00.568109+00:00 (updated-by): Updated: section:notes
- 2026-12-04T12:05:01.377245+00:00 (updated-by): Updated: section:notes
- 2026-12-04T12:15:52.332587+00:00 (updated-by): Updated: section:notes
- 2026-12-04T12:33:53.261108+00:00 (updated-by): Updated: section:notes
- 2026-12-04T13:22:44.749699+00:00 (updated-by): Updated: section:notes
- 2026-12-04T13:26:08.904648+00:00 (updated-by): Updated: section:notes
- 2026-12-04T13:26:51.036215+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9816
- RV9817
- 2026-12-04T14:16:32.581855+00:00 (updated-by): Updated: section:notes
- 2026-12-04T15:25:49.992870+00:00 (updated-by): Updated: section:notes
- 2026-12-04T16:17:09.384019+00:00 (updated-by): Updated: section:notes
- 2026-12-04T16:26:28.641120+00:00 (updated-by): Updated: section:notes
- 2026-12-04T16:57:54.061900+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:10:12.835388+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:11:25.713135+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:12:58.359022+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:48:25.545531+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:55:55.815381+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:16:29.148491+00:00 (updated-by): Updated: section:notes
- 2026-12-15T20:04:58.270072+00:00 (updated-by): Updated: section:notes
- 2026-12-15T20:05:03.430447+00:00 (state-transition): State: pending → superseded
