# Native IQ2 helper implementation, partial qualification

Owner-directed pass 33, local commits only. **READY (partial)**: native implementation retained; complete hardware/start/fit qualification remains open. No full DeepSeek model load, no release, no push.

## Implemented

- Exact IQ2 encoding recognition and checked device sizing from libquant's PlaneKind, the native layout's block definition. Actual candidate `rad-info`: text layers40, hidden5120, expert intermediate2304, routed experts384, top-k6. One device expert9123840 bytes. All text experts pass `backend_accepts`.
- Helper ownership respects the metadata text layer count. Directory43 also contains auxiliary MXFP4 entries; this text-only configuration disables speculation and vision. Containers without layer metadata retain their existing directory-derived behavior.
- One dispatch at `Runner::enqueue_lane` selects native IQ2 execution by the loaded format. W4NL64/block-FP8 continue through their existing execution body. Native weights use the existing load/relayout/slot machinery; generation snapshots borrow its device views. No second loader or IQ2 extension to the legacy arithmetic.
- Native `Builder`/`MoeQ` declaration, `Ctx`, residency updates, external routes, BF16 input/output, existing helper stream, completion and chunk release. Native lanes wait for the host-visible request before binding its layer/generation. Existing BF16 mailbox storage is staged directly, with no second quantizer.
- Managed libr2 opt-in to native ggml declarations and units, plus BF16 gate support. Its managed rewrite removes the gfx12 prefetch hint and replaces the unsupported packed BF16 dot with two FP32 products. One shared upstream kernel family; no pinned source edits.
- gfx1030 already permits helper roles; no engine-role broadening. DeepSeek helper YAML now names the required `libr3moe` topology plugin.

## Observed validation

- Matched worker/mailbox graph builds; scoped host tests56/56; expert ownership test passes; backend contract test passes; managed patch applicability/idempotence/admission tests3/3 pass. Kernel configure-input test passes.
- Real leased R9700/gfx1201: native IQ2 request finite/written canary passes rows1/8/512 at the actual candidate geometry above. Test uses synthetic packed weights borrowed by the native declaration, not the full model. Native arena75.55MiB at512 rows. This is a request canary, **not** an independent full-FFN scalar proof or real helper/engine startup.
- Existing cached scalar checker on gfx1201:30/30 reference-bound cases pass. Overall192 checks/4 failures: cross-pass dropped-slot bit equality. The cached checker may predate the stable dropped-slot identity fix; a fresh checker was rebuilt, but rerun was refused by a newly acquired multi-card lease. No bit-equality claim and no overall oracle-pass claim.
- Initial gfx1100 attempt used a cached provider lacking ggml rows: declaration refused and row checks failed for missing rows. Installed2041.19.4 provider has the required rows; correct-provider rerun was lease-refused. gfx1030 qualification was lease-refused. Task-acquired leases released.
- Changed `bc-serve explain` passes offline intent admission after an explicit `handoff.heat=none` placeholder: helper budgets28985/13753MiB, configured host pool81920MiB/rank and reserve38614MiB. The placeholder is not a real heat source. Explain is offline: these are derived budgets/configuration, **not** a measured native host-pool requirement, fit or new shortfall against191GB.

## Remaining changes, in order

1. Charge/reserve native per-lane arenas before the helper expert budget is split, qualify request layer/generation rebinding and completion in the real helper startup, and run the affected start/canary (including the unchanged W4 baseline).
2. Finish the managed libr2 build and use fresh checker/provider binaries for IQ2 scalar bounds at rows1/8/512 on gfx1030/gfx1201/gfx1100; preserve and diagnose the cached checker's dropped-slot failures instead of treating its partial bound pass as full qualification.
3. Supply a real DeepSeek heat seed, compose a bundle containing the changed patch/components, and obtain a plan-only native memory receipt without starting the278GB model. Reconcile helper/native arena and host-pool demand; report fit or the exact new byte shortfall against available memory.

The raw evidence and reproduction sources are retained under the configured work root's `work/native-helper-iq2-b/`. See `receipts.sha256`; evidence/build artifacts must be preserved. The coordination report has the exact live state and pass30 merge overlaps. RUM22/RUM19 remain pending.

## Pass36 follow-up: gfx1030 gates pass, engine qualification open

Local commits `9fadc2b56`, `d8ac8c489`, `8bad95a5f` replace first-request allocation with native lane startup preparation and account actual prepared VRAM in the worker admission check. Ctx owns its native queue; lane events use native APIs and registered-host copies use host addresses. IQ2 code-only expert slots no longer charge empty scales or require nonexistent scale pointers. The compare fixture now publishes its lane identity. Product changes: **+70/-72, net -2 lines**. No push or release.

The matched worker/mailbox build and all 56 scoped CPU tests pass. Managed libr2 and the exact composed bundle build with FFmpeg ON. On leased gfx1030, two fresh scalar processes pass 192 checks each at actual D=5120/F=2304/E=384/K=6, rows 1/8/512, with identical hashes. Preserve the initial process's GPU memory-access fault; its cause remains unexplained. Both tested real checkpoint layers 0/1 pass mapped worker requests at rows 1/8/512 with finite, nonzero outputs. This is two loaded experts per layer and bootstrap-generation admission, not whole-model inference or a generation-transition test.

The external independent oracle's 44-file manifest verifies, and its NumPy decode matches a verbatim C decoder for 32768 float values. Its initial provisional files changed while being produced; those early comparisons are invalid. Its final `iq2_ref.py` lines 840/895 also multiply encoded BF16 integer words in the down projection. The external effort was left unchanged. Supplemental references in task scratch decode its BF16 intermediate before its independent FP64 down GEMM, following its published precision contract. Native full-FFN relative L2 is 0.0023353646/0.00231764743/0.00234391321 for rows 1/8/512, below the existing 0.005 gate; the comparison explicitly adjusts the route weight from FP32 to the helper's BF16. No claim that the published erroneous output vectors passed.

A real calibration-ranked warm-start seed was exported from the candidate's 61440 imatrix-profile records: duplicates agree, all 15360 text-expert cells are covered, and 12313 popularity levels yield a 196608-byte hot-first ordinal seed. It is not measured decode traffic. Offline explain admits it. The independent tensor budget estimates 116652649192 bytes host without MTP on all four cards versus 191000000000 bytes, but reuses overhead assumptions; this is not a native fit receipt.

Still open: serving must charge native arenas before its expert-budget split; worker startup allocation alone does not close this. The actual native declaration reserves 633737216 bytes per 4096-row arena including scratch (79224832 at 512 rows), plus pointer tables and queues. gfx1100/gfx1201 qualification, a real engine start and W4 regression start, and the native plan-only host-demand receipt remain pending the coordinated GPU window. GPU0-2 production was untouched, and every task GPU3 lease was released. No 278 GB model start.

Raw reproducibility inputs, failed attempts and current receipts are retained under `$BC_WORK_ROOT/work/native-helper-iq2-c/`; see `receipts-pass36.sha256`. RUM22 and review RV9822 remain open.

The shared W4 worker regression also passes on gfx1030 with actual checkpoint expert payloads and its existing CPU scalar FFN oracle: relative L2 is 0/0.0004923108/0.0012099935 for rows 1/8/512 (max absolute error 0/0.000061035156/0.00024414062). This remains an in-process mapped worker harness, not an engine-start receipt. The independent source and all 44 manifest-verified vectors are retained in the task work-root snapshot, with source hash matching the supplemental contract receipt.
