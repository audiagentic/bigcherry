# Radiance 2.11.0 to 2.12.0 upgrade and coverage plan

| Order | Owner | Exit |
|---|---|---|
| 1 | [RUM64](../../completed/patching-radiance-upstream/RUM64.md) | Frozen control and reviewed upstream coverage |
| 2–3 | [RUM65](../../completed/patching-radiance-upstream/RUM65.md) | Minimal port and recorded pin-bump PASS |
| 4 | [RUM66](../../completed/patching-radiance-upstream/RUM66.md) | Paired release qualification and regression decisions |
| 5 | [RUM67](../../completed/patching-radiance-upstream/RUM67.md) | Installed archive verified and Gate E recorded |

**Decision.** Qualify [v2.12.0](https://codeberg.org/StillDeadcode/radiance/src/commit/45bdf760b6269c60f172a84ff5cad84107717569)
as a parity upgrade. Remove proven duplicates before porting the remaining
changes. Defer new defaults, model conversions and performance experiments to
their owners. Preserve the installed 2110 release for comparison and rollback.

[The 2.9 to 2.11 port](https://github.com/audiagentic/bigcherry/pull/3258)
crossed two ABI changes, needed a serving contract refresh, and exposed
missing gfx1030 dot products and missing attention build units.
[RUM61](../../completed/patching-radiance-upstream/RUM61.md) separates GDN ordering, kernel tile and draft acceptance
losses. [RUM63](../../completed/patching-radiance-upstream/RUM63.md) records metadata and diagnostic failures that a
production build missed. Recheck those cases against the live branch.
Use the [bump procedure](../../../../.claude/skills/bump-radiance/SKILL.md),
[coupling checklist](../../../reference/engines/radiance/BUMP_COUPLING.md)
and [pin gates](../../../reference/build/PIN_BUMP.md).

## Phase 1. Freeze and audit

Snapshot on 2026-12-22 at BC `f0107d3d5`. The installed version must be
measured again at execution. Codeberg's annotated tag `f9fd1a60` peels to
`45bdf760b6269c60f172a84ff5cad84107717569`. Its raw parent is the current
`127f164786e107d2c93c7021d9711db1c06a4a43` pin. Both report upstream ABI
52. The ABI header, layout rows, builder, runtime and op schemas changed.
Verify composed layout and every plugin independently.

Run with the project environment and `PYTHONPATH=tools` in the bump worktree.
Keep full reports under the configured evidence root.

```sh
python3 -m bigcherry --engine radiance pin-status
python3 -m bigcherry --engine radiance pin-triage v2.11.0 --json
python3 -m bigcherry --engine radiance pin-triage v2.12.0 --json
python3 -m bigcherry --engine radiance patch-footprint --out-dir "$SCRATCH/footprint"
```

The current pin returned clean. Target triage returned `patches-affected`
with 461 changed files, 93 changed patch target files across 66 packages,
seven changed rewrite inputs, zero declared coupling or drift failures,
30 manual anchors in nine packages and zero verified automatic repairs.
These counts describe exposure. They do not predict the number of failed
patches. Run exact rebase checks after resolving the history issue.

**First blocker.** All five owned origins report non-ancestor. The fetched
target itself appears in the mirror's shallow boundary. Have the mirror
owner restore the missing history via a bounded deepen and verify ancestry
from each `last-integrated` with `git merge-base --is-ancestor`. Repeat
triage. Stop if provenance remains unresolved. Never edit the shallow file
or advance the records just to pass. Direct blob comparisons from
`components/libr4d-bc/origins.toml` give this independent screen.

| Origin | Last integrated | Target comparison and action |
|---|---|---|
| gen_iqr_embed.hip, r4d_logits_vocab.hip | e96d7d3f | Identical. Confirm clean after restoring history. |
| r4d_gemm_iqr.hip | fb0b4a3c | +145/−2. Three-way review the new dispatch and templates against the owned IQR GEMM. |
| r4d_gemm_8a8_prefill.h | 127f1647 | Identical. Preserve the earlier deliberate extraction divergence. |
| r4d_gemm_i8a8.hip | 127f1647 | +7/−28. Compare the extracted narrow and split-K host rules separately from the new chaining policy. |

For changed units record take/skip per hunk, run the overlay build and leased
measurement with dispatch and numerical proof, then update only the reviewed
origins. Check the seven rewrite inputs in the bare tag and composed tree,
including the two collective files, gqa8 and h256-gqa6 attention, fused quant,
i8a8 and hc_bf16. Include generated units after patching.

Freeze the installed archive digest, installer, config and model hashes,
reference data, build and plugin IDs, ordered cards, power, toolchain and
fresh plan. Resolve new or removed packages, dependency edges, experiments,
component inputs and profile changes since this snapshot. Check scale-group
alignment of every local shard and offset, head and KV geometry, model
encodings and helper wire support before starting devices.

## Phase 2. Remove duplicates and port surviving behavior

On the implementation branch coordinate the shared vendor transition with
other users. Start the orchestrator before making pin changes. Keep the same
run identity through typed stops and rerun invalidated stages after repairs.

```sh
nice -n 15 python3 -m bigcherry --engine radiance pin-bump v2.12.0 --source radiance --build stock --platform linux-radiance
# After correcting a reported stop
python3 -m bigcherry --engine radiance pin-bump v2.12.0 --resume
```

### Retirement candidates

| Patch | Release evidence | Required comparison without the patch |
|---|---|---|
| rad0113 | `core/device/aql.cpp` removes chain_room and `libr4d/r4d_gemm_i8a8.hip` drops i8_kpar_chain_ok. | Check every #1486 hunk, ordered launch stamps, TP2 and TP3 hang soak. Resolve rad0114 and unit-sharing before archival. |
| rad0117 | `arch/qwen4exp_fp8/rad_block_mtp_hc.h` now sets `ngroup = hc.hc`. | Compare draft acceptance by position on text and JSON, tokens per step, verifier outputs and wall rate. |
| rad0122 | `core/text/chatparse.cpp` and the new Muse parallel-call cases in `tests/chatparse_test.cpp`. | Replay GLM02's six requests, streamed and complete. Check exactly-once calls, content and reasoning separation. |
| rad0123 | `libr3d/r3d_moe_gemm_mxfp4a8.hip` handles group width and E8M0 zero 0x00400000. | Compare both projections against the host oracle on XTX, including group 32/128, signed codes and boundary rows. Preserve any later BC tile work separately. |
| rad0124 | `core/sched/batch.cpp` caps full-group pitch. BC instead padded sparse score storage. | Exercise aligned and partial pages, lookahead, resume and final legal token at 262K and 1M. Check index/core pitch equality and scratch bounds. Resolve rad0126's prerequisite. |

**Partial overlap.** rad0114 removes barriers only for unshared cards and
unconditionally chains two output heads. The tag retains peer barriers and
uses `r4d_chain_rows_ok` for both heads. Start with upstream safety behavior.
Measure peer and head changes independently with sole and shared card load,
hang watchdog and ordering traces. Keep only justified deltas. Check
rad0112/115/116 separately for spills, tile selection and K-parallel order.

### Manual anchor queue

| Patches | Count | Inspection before updating anchors |
|---|---:|---|
| rad0019 | 1 | `rad_linear.h` dense scale view, shard offsets and FP8 scale groups |
| rad0051 | 3 | `rad_gpu_shapes.h` stores and attention, gated-Q stream fold and BF16/I8 round trip |
| rad0081 | 4 | Config, core and memory tests for verify on a tier miss |
| rad0082, rad0083 | 4 + 5 | Port cache-method hooks before early publish. Check prefix lifetime, cancellation, eviction and repeat hits. |
| rad0113, rad0114 | 1 + 2 | Resolve upstream chaining overlap first |
| rad0121, rad0122 | 9 + 1 | Rebuild Glimmer ownership around mixed linears, Q/K/V, gates and FFN. Test TP2 and TP3 with rad0120 and DFlash2. Resolve parser separately. |

Archive superseded packages unchanged with successor and evidence in
`patches/archive/ARCHIVE.md`. Update `requires`, unit sharing, recipe sets,
decode-211 and NCK experiments, release selections, test digests and docs in
the same change. Retain old comparison arms as historical evidence. Resolve
partial overlap through narrow hooks or owned components. Never silently
replace a failed arm with a different workload.

## Phase 3. Prove the extension boundary and bundle

| Surface | Decision and proof |
|---|---|
| libr3d, libr2d, libgeneric-gfx11 | Compare upstream providers by operation, encoding, rank shape, architecture and selected row. Check gfx1030 integer dots, gfx1100 draft coupling and missing launch units. |
| libr3d-bc, libr2d-bc, libr4d-bc | Prove native rewrites and owned overlays on gfx1100, gfx1030 and gfx1201 respectively. Verify library order and actual winning kernels, scale numerics, layout and code objects. |
| serving and moe-remote | Regenerate contract copies through their owner. Verify edition, parser and option defaults, helper wire, plan replay, fresh admission, shutdown, no-route layers, host spill and combine. Native MoE support alone cannot retire remote workers. |
| scheduling, kv-cache, recorder | Audit CMake hooks and build identity inputs beyond the eight component manifests. Test mixed prefill fairness, prefix publication, tier restore, recorder wire and disabled cost. Host-backed SDSA does not replace BC mixed-cache formats. |
| Ownership and collective extensions | Preserve uneven TP3, mixed architectures, independent zero shares, whole experts and weighted heads. Stock Nano admits 1/2/4 ranks. Width splitting differs from assigning whole experts. Reuse upstream capabilities where available and reject unsupported combinations explicitly. |

1. Check the committed transition, vendor identity, component `built-against`,
   2120 release line and current build patch sets. Keep the production and
   diagnostic source boundaries intact.
2. Run `patch-rebase-check --source NAME` for radiance-native, radiance,
   radiance-diag, radiance-routing-evidence and radiance-vtp44-evidence,
   then `patch-rebase-check --all`. Exercise each surviving experiment with
   its dependencies. Explicitly revisit rad0044 replay and rad0077 shadow.
3. Run `patch-compose-check`, `patch-lint`, component builds, child-process
   plugin ABI and layout checks, CTest and CPU smoke through the proper
   lane. Pair radiance-diag with moe-diag. Inspect the actual binary and
   plugin home. Require unskipped `pin-bump` PASS on the implementation
   branch, generated `releases/v2.12.0.json` and index, and consistent pin.
4. Regenerate enhancement summaries, update version references, check patch
   metadata, naming, shared units and catalog. Run the full card-free suite
   before push. Refresh contract copies and generated arms from their inputs.

```sh
python3 -m pytest -n 4 tools/tests/{core,release,hardware,patch,campaign,lab,bench} tools/tests/test_docs_catalog.py
```

## Phase 4. Compare real deployments

Take the whole `gpu` lease for all device work, including probes. Avoid
heavy builds during another measurement. Use matched old and new builds,
the same stock power and model, and matching settings from each revision.
Capture one fresh plan per build in separate work roots. Use a shared
measured plan for parity and keep admission active. Record all changes in
KV pool, host allocation and per-rank free memory.

| Workload | Required observations |
|---|---|
| Deployed YAML roster | Inventory all top-level profiles again. Explain, measure, launch, health, completion, drain, named restart and admission. Include engine-only, helper and mixed architectures. Keep candidates separate. |
| Kernel and quality | Run configured `accept` checks including own rows, Hadamard quant, helper A/B and helper KLD. Run 27B native KLD against the fixed reference. Disable drafts only in raw quality arms. Match tokenizer, positions and KV dtype. |
| Qwen 27B | Decode 1 and 6 streams, 44K prefill, cold 27K TTFT, warm reuse and ten minutes at maximum deployed context. Exercise long and capacity variants. |
| Flash-Next | Run `flashnext-parity.sh` with three launches per build in both orders across the pairs. Include 4-GPU helper handoff, 6900 tail/combine and cache variants. Check forced expert moves and stop behavior. |
| Qwen4 and Glimmer | Test XTX pair and deployed R9700/TP3 variants. At 1 and 8 requests separate prefill, acceptance, step time, tool calls and DFlash2 verify. Include the Gate E IQ8R presets. |
| Nano experiments | Compare TP1, then NCK08 A and B with fixed expert ownership. Verify sparse scores, mixed-cache quality and NCK10 helper separately. Refer to NCK13–20 for further testing. DFlash2 requires matching draft weights. No implied promotion. |

Run at least two interleaved launches per arm and a third pair on noise or
failure. Use at least three pairs for six-stream decode. Report ranges and
medians, TTFT, engine decode after the last first token, aggregate rate,
accepted tokens/step, p95 gaps, sessions and faults. Gate on the reference
job thresholds and old-arm spread. Re-record any mismatched workload with
the old release. Investigate losses in this order: KV capacity and warm
hits, actual row dispatch, ordered AQL packets, spills and tile choice,
draft acceptance, exposed transfer and synchronization. Use diagnostic
builds to localize and production builds to confirm. Record owner approval
and follow-up for any accepted regression. Rerun affected checks after fixes.

## Phase 5. Release and recover

- Record implementation Ledger events and compact evidence with the exact
  source, archive, model and test IDs. Confirm the release record and index
  are in the checked bump PR. Merge only after qualification.
- From merged main follow [release procedure](../../../reference/build/RELEASES.md).
  Run `pin-release v2.12.0 --evidence @evidence.txt --summary @summary.md --dry-run`
  under the Radiance engine selector. Review the 2120 line and rerun with
  `--yes` when authorized. Confirm the release PR, tag, assets and checksums.
- Install separately with the new archive's own `bc-release`. Verify and run
  `tools/lab/radiance/gate-e.sh <bundle-tag> --wait` with its lease procedure.
  Record the [Gate E result](../../../evidence/2026-11-24-gate-e-runs/README.md).
  On failure stop promotion, restore the saved 2110 runtime, configs and
  compatible plan, verify health and replay the failed workload. Preserve
  the failed archive and logs. Keep RUM67 open until requalified.

## Patch inventory at triage

The 73 packages include 50 in serving-core. Counts below are changed target
files and manual anchors per package. A zero still requires composition
and behavior tests. For each row record the upstream symbol, remaining BC
behavior, disposition, dependencies, positive and refusal tests, and proof
in the bump evidence. Reconcile new entries against the live recipes.

| Package | Selection | Files | Manual |
|---|---|---:|---:|
| `rad0002_moe_remote_handoff` | serving-core | 11 | 0 |
| `rad0004_moe_remote_diagnostics` | moe-remote-diag | 1 | 0 |
| `rad0010_routing_evidence` | routing-evidence | 2 | 0 |
| `rad0011_plan_memory` | serving-core | 1 | 0 |
| `rad0016_vtp14_rank_code_selection` | serving-core | 6 | 0 |
| `rad0017_vtp14_n3_shared_rendezvous` | serving-core | 5 | 0 |
| `rad0018_vtp14_n2_tp_ownership` | serving-core | 8 | 0 |
| `rad0019_vtp14_n2_tp_ownership_fp8` | serving-core | 4 | 1 |
| `rad0020_vtp14_tp3_pipelined_prefill` | serving-core | 6 | 0 |
| `rad0021_vtp14_weighted_twoshot_3rank` | serving-core | 3 | 0 |
| `rad0024_ts3_decode` | serving-core | 1 | 0 |
| `rad0025_multiseq_pipelined_prefill` | serving-core | 5 | 0 |
| `rad0026_mixed_pipelined_prefill` | serving-core | 2 | 0 |
| `rad0027_mixed_one_pipelined_prefill` | serving-core | 2 | 0 |
| `rad0028_rank_consistent_block_drafts` | serving-core | 2 | 0 |
| `rad0029_rank_own_split` | serving-core | 1 | 0 |
| `rad0030_int8_pipelined_prefill` | serving-core | 0 | 0 |
| `rad0032_ts3_duplex` | serving-core | 4 | 0 |
| `rad0033_ts3_once` | serving-core | 4 | 0 |
| `rad0036_prefill_governor` | serving-core | 9 | 0 |
| `rad0043_expert_stats_protected` | rad0043-diagnostic | 1 | 0 |
| `rad0044_expert_route_record_replay` | route-record-replay-diagnostic | 16 | 0 |
| `rad0048_abi44_kv_contract` | serving-core | 5 | 0 |
| `rad0049_qwen4exp_e4m3_kv` | serving-core | 4 | 0 |
| `rad0050_b16_kv_runtime_contract` | serving-core | 6 | 0 |
| `rad0051_b16_kv_kernels` | serving-core | 7 | 3 |
| `rad0052_b16_kv_geometries` | serving-core | 8 | 0 |
| `rad0055_step_phase_trace` | step-phase-trace | 5 | 0 |
| `rad0060_ltx2_tp3_linear_declare` | ltx3-c01-diagnostic | 0 | 0 |
| `rad0063_vhead_world_ranks` | outside patch sets | 0 | 0 |
| `rad0064_owned_weighted_head` | serving-core | 0 | 0 |
| `rad0070_managed_native_entry` | serving-core | 3 | 0 |
| `rad0073_growth_error_status` | serving-core | 1 | 0 |
| `rad0074_session_beyond_pool` | serving-core | 1 | 0 |
| `rad0076_tier_kernels_per_rank` | serving-core | 4 | 0 |
| `rad0077_aql_karg_shadow` | outside patch sets | 6 | 0 |
| `rad0078_sessions_fresh` | serving-core | 3 | 0 |
| `rad0079_tier_rebind_lost` | serving-core | 4 | 0 |
| `rad0080_tier_host_tokens` | serving-core | 11 | 0 |
| `rad0081_tier_verify` | serving-core | 11 | 4 |
| `rad0082_kv_cache_method` | serving-core | 18 | 4 |
| `rad0083_prefix_early_publish` | serving-core | 13 | 5 |
| `rad0084_step_time_histogram` | outside patch sets | 5 | 0 |
| `rad0085_recorder` | outside patch sets | 7 | 0 |
| `rad0086_tier_tail_attribution` | outside patch sets | 12 | 0 |
| `rad0091_f1_native_routed_test` | outside patch sets | 1 | 0 |
| `rad0092_selected_load` | outside patch sets | 2 | 0 |
| `rad0094_f1c_iq8r_host_test` | outside patch sets | 1 | 0 |
| `rad0095_stream_keepalive` | outside patch sets | 8 | 0 |
| `rad0098_explicit_rank_arch` | serving-core | 1 | 0 |
| `rad0099_allow_mixed_arch` | outside patch sets | 3 | 0 |
| `rad0101_qwen4_whole_expert_split` | serving-core | 0 | 0 |
| `rad0102_native_device_weight_tables` | serving-core | 3 | 0 |
| `rad0105_candidate_recall` | outside patch sets | 1 | 0 |
| `rad0106_moe_route_observer` | serving-core | 1 | 0 |
| `rad0107_gdn_update_no_spill` | serving-core | 0 | 0 |
| `rad0109_qkv_multi_group_256` | outside patch sets | 2 | 0 |
| `rad0111_moe_route_report_opt_out` | serving-core | 1 | 0 |
| `rad0112_int8_kpar_launch` | serving-core | 1 | 0 |
| `rad0113_aql_chain_upstream` | serving-core | 2 | 1 |
| `rad0114_chain_beyond_upstream` | serving-core | 3 | 2 |
| `rad0115_moe_down_tiles` | serving-core | 0 | 0 |
| `rad0116_kpar2_unchained_only` | serving-core | 1 | 0 |
| `rad0117_mtp_grouped_norm` | serving-core | 1 | 0 |
| `rad0119_qsa_score_row_libr3d` | serving-core | 1 | 0 |
| `rad0120_glm03_kvfirst` | serving-core | 3 | 0 |
| `rad0121_glm04_museglimmer_owned` | serving-core | 2 | 9 |
| `rad0122_muse_channel_parser` | serving-core | 2 | 1 |
| `rad0123_nck03_mxfp4_scales` | outside patch sets | 1 | 0 |
| `rad0124_nck02_sparse_pitch` | outside patch sets | 1 | 0 |
| `rad0125_nck05_ownership` | outside patch sets | 1 | 0 |
| `rad0126_nck06_nemochonk` | outside patch sets | 8 | 0 |
| `rad0127_nck04_sparse_i8` | outside patch sets | 6 | 0 |
