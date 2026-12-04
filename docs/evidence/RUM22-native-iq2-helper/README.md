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
