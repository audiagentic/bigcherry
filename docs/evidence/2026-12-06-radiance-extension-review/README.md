# Radiance extension and shared-engine alignment review (2026-12-06)

GPT review, read-only, of main `d4c937425` against the owner's primary objectives: Radiance extensions instead of
source patches, and helpers driven by reusing the engine. Recorded as received (table layout restored). Checked
against the tree when recorded: 41 patches, 669 upstream anchors and 94 upstream files in the standard composition,
and 19 active `.rw` files in libr3 and libr2. The patch classes, proposed upstream hooks and helper findings are the
review's own and are confirmed or corrected as each is worked (RUM16, RUM21, RUM26).


## Executive conclusion

The primary measure of success should be how little upstream Radiance source BigCherry needs to modify, and how much implementation the engine and helpers genuinely share.

My previous ranking by lines removed was insufficient. Moving 1,000 lines into a properly registered kernel plugin can be a significant architectural improvement even if the total line count barely changes. Conversely, deleting 1,000 lines of unused tests may have almost no effect on future Radiance upgrades.

The revised priorities are:

1. Stop modifying upstream kernel implementations and registries wherever the public plugin contract is sufficient.
2. Make helpers execute the same blocks, resolve the same operations and consume the same kernel providers as the engine.
3. Reduce unavoidable core changes to narrowly defined, generic hooks that can be proposed upstream.
4. Delete obsolete implementation as a consequence of the above.

## A. Upstream patch exposure

#### Verified upgrade baseline

Reviewed main: d4c937425, following PR #2255.

There is an important correction to the patch baseline: 49 is the union of five source compositions; the standard production radiance composition contains 41 patches. Both matter for maintenance, but they should be measured separately.

| Current exposure | Count |
| --- | --- |
| Standard production patches | 41 |
| Union of composed patches | 49 |
| Union anchor edits | 826 |
| Anchors directly targeting upstream files | 794 |
| Anchors targeting BigCherry-created files | 32 |
| Distinct upstream files touched | 103 |
| Those files changed between upstream 2.4.1 and 2.5.0 | 68 |


Source: docs/evidence/radiance-patch-footprint/footprint.json, compared against the actual upstream Git tags.

The vendor repository records this particular release interval as one upstream commit, e96d7d3f. Consequently, per-file commit frequency cannot meaningfully distinguish hotspots over this interval. Instead, two directly measurable indicators are used:

* Number of a patch’s upstream files changed by the upgrade.
* Total lines added and deleted in those files between the two tags.

The latter measures exposure to upstream change, not the number of patch conflicts actually encountered.

#### Classification rules

Each patch receives one primary classification:

* Class 1: Move wholly to an existing Radiance extension.
* Class 2: Move the extensible portion; retain a specific generic core hook.
* Class 3: Core functionality for which Radiance currently offers no adequate extension.
* Class 4: Delete if obsolete, superseded or unnecessary.

A kernel plugin is not a general-purpose extension to the scheduler, allocator or server. Those are different ownership boundaries.

The applicable public contracts are in vendor/radiance/docs/PLUGIN.md:

* Sections 1–3: kernel exports, constraints and operand extents.
* Section 4: instance lifecycle, scratch, layout, relayout, unrelayout, operand shape, fusion equivalence and tunables.
* Section 5: engine-managed queues and launch restrictions.
* Section 7: new operation schemas where no standard operation exists.
* Sections 8 and 11: architecture declaration and step execution.
* Section 10: device-specific libraries and collective operations.
* Sections 12–13: quantiser extensions and plugin building/loading.

In particular, section 11 confirms that architecture plugins can reuse the installed MoE and attention block headers. This is the correct direction for shared model execution, rather than maintaining patched copies of each model architecture.

### A1. Patches that can move to plugins or be retired

Ranked by prospective upstream anchors removed, with upstream file churn as the secondary ordering.

Table definitions:

* Anchors: all authored anchors / anchors directly targeting upstream.
* Remove: proposed upstream anchors eliminated from the patch composition.
* Churn: changed files / files touched, followed by total upstream lines changed between the two releases.
* V: source contract or purpose verified.
* S: replacement or retirement remains to be qualified.
* †: Not included in the standard production composition.

All patch references below refer to their respective engines/radiance/patches/package/patch.py.

| Patch and purpose | Class | Anchors | Remove | Churn | Replacement and confidence |
| --- | --- | --- | --- | --- | --- |
| 0051 B16 KV kernels | 2 | 46/43 | 31 | 11/12; 10,960 | Kernel plugin for attn_paged, kv_store, fused store and shape hooks. Retain packed-layout admission and reference restrictions. V/S |
| 0055† Step-phase tracing | 4 | 30/30 | 30* | 4/5; 105 | Retire persistent diagnostic patch once measurements no longer require it. Native profile-ops is not an exact substitute. S |
| 0042† Packed KV self-tests | 4 | 24/24 | 24 | 2/2; 11,944 | Remove patched upstream self-tests; preserve necessary cases using existing plugin/unit harnesses and opd_shape. V/S |
| 0033 Two-shot write-once | 1 | 18/18 | 18 | 4/5; 14,476 | Exact all_reduce plugin row, constraints and tunables, shared collective lifecycle. V/S |
| 0032 Two-shot duplex | 1 | 18/16 | 16 | 4/5; 14,476 | Same collective provider as 0033, with measured duplex tunables. V/S |
| 0046 Retained MoE rows | 1 | 11/11 | 11 | 5/7; 17,125 | Delete retired block-FP8 weight implementation. Register still-needed had_quant_act_fp8 row in a shared provider. V/S |
| 0053 V4/K6V4 cache layouts | 2 | 50/31 | 11 | 12/14; 10,240 | Packed attention/store plugin rows; retain generic physical KV-layout contract. V/S |
| 0045† Expert route replay | 2 | 35/35 | 11 | 13/16; 8,916 | Plugin-defined router_topk_replay op (section 7), kernel, shapes and schema. Retain route-injection and replay-input lifecycle hook. V/S |
| 0052 B16 geometries | 2 | 26/23 | 11 | 8/9; 4,321 | Geometry-constrained attn_paged rows; retain architecture/cache admission and drafter layout selection. V/S |
| 0049 Qwen4exp E4M3 KV | 2 | 12/12 | 8 | 5/5; 14,271 | Register page-4 attention rows. Upstream 2.5.0 already supplies the fused E4M3 stores. Retain necessary architecture geometry declaration. V/S |
| 0023† One-shot timeline | 4 | 7/7 | 7* | 0/1; 0 | Retire diagnostic kernel instrumentation, or keep solely within an owned collective provider if required. S |
| 0054 FP8 prefill products | 2 | 24/23 | 6 | 10/12; 18,942 | Plugin attention rows; retain explicit numerical-mode declaration. Lossy QK/PV choices must not become ordinary performance tunables. V/S |
| 0017 Shared rendezvous | 2 | 10/10 | 6 | 4/5; 5,485 | Plugin collective init/fini and owned rendezvous implementation; retain shared-group state hook if different providers still cooperate. V/S |
| 0031 Two-shot timeline | 4 | 6/6 | 6* | 0/1; 0 | Remove production diagnostic patch; retain only necessary provider-local instrumentation. S |
| 0022 Tune-pin config | 4 | 4/4 | 4 | 2/4; 3,149 | Native RADIANCE_TUNE and tune cache already exist. Remove duplicate engine config option after consumer migration. V/S |
| 0021 Weighted two-shot | 1 | 7/4 | 4 | 2/3; 2,893 | Exact all_reduce provider with weighted shard selection and instance state. V/S |
| 0004† Remote-MoE diagnostics | 4 | 4/4 | 4* | 1/1; 336 | Retire shadow/mask-only diagnostic patch if existing qualification no longer consumes it. S |
| 0012 Helper kernel configuration | 4 | 3/3 | 3 | 2/2; 11,583 | Remove bc_r4d_configure_helper when both roles use native row selection and tunables. V/S |
| 0024 Three-rank decode collective | 1 | 3/3 | 3 | 1/1; 2,803 | all_reduce row with measured ts_min axis; share provider with 0021/0032/0033. V/S |
| 0008 HC up-mix sweep | 1 | 1/1 | 1 | 0/1; 0 | Native HC kernel row with tunables/tune_valid rather than private RAD_HC_UPMIX_RT dispatch. V/S |


* Conditional diagnostic retirement. I have not established that every current consumer is unreachable.

The proposed partial removals are based on counts of the actual kernel and registration file edits, rather than percentages guessed from patch size.

For example:

* 0051: 31 upstream anchors in device implementation and shape files. Four reference-library anchors and eight architecture/test anchors remain outside this initial migration.
* 0045: nine anchors in libgeneric and two in abi/rad_op_schemas.h can be targeted through plugin registration. Core replay handling remains.
* 0054: six anchors in libr4d can move independently of its numerical-mode and architecture configuration.

This is an architectural migration estimate, not a claim that these changes have already been successfully implemented.

### A2. Core changes that cannot honestly be called plugins

All remaining 29 patches fall into class 3 under a conservative interpretation of the owner’s direction.

Copying an upstream architecture or shared block into a BigCherry architecture plugin simply to avoid patching its original file is deliberately excluded. That would reduce the reported anchor count while creating another upstream-derived implementation to maintain.

The unpatched loader also refuses duplicate architecture/quantisation claims (core/plugin/loader.cpp:316). An architecture plugin is not a transparent override mechanism for individual functions in an existing architecture.

The following table is ranked by upstream file churn. Immediate removal is zero for each, pending a native equivalent or an appropriate upstream hook. The anchor column identifies the eventual retirement opportunity.

| Patch and purpose | Anchors | Churn | Missing extension or upstream facility |
| --- | --- | --- | --- |
| 0082 KV cache method | 76 | 13/21; 7,205 | Cache-retention and eviction policy interface covering prefix, tier and scheduler ownership |
| 0083 Early prefix publication | 35 | 8/14; 6,574 | Native committed-prefill publication lifecycle and visibility contract |
| 0036 Prefill governor | 24 | 6/10; 5,458 | Scheduler admission/order policy hook |
| 0081 Tier verification | 27 | 8/13; 4,225 | Native copy-completion verification callback before restored pages become visible |
| 0050 Packed KV runtime | 17 | 4/8; 3,992 | Typed physical KV-storage descriptor used by declaration, allocation, binding and streaming |
| 0018 Asymmetric TP ownership | 12 | 8/10; 3,734 | Generic per-rank tensor and head ownership declarations |
| 0020 Pipelined prefill configuration | 12 | 5/7; 3,723 | Native architecture pipeline options and reusable block scheduling parameters |
| 0016 Rank code selection | 37 | 7/11; 3,702 | Native heterogeneous device assignment and per-rank kernel eligibility |
| 0080 Restored host-tier tokens | 27 | 10/13; 3,680 | Native restoration accounting at admission |
| 0044† Expert route recording | 14 | 5/7; 3,394 | Route observer exposing actual token/slot/expert selections |
| 0028 Rank-consistent drafts | 11 | 3/3; 3,320 | Shared DFlash2 proposal synchronization before verification |
| 0027 Mixed single-sequence pipeline | 14 | 4/4; 2,965 | Shared block execution over row/sequence slices |
| 0019 Quantised asymmetric TP | 15 | 6/6; 2,018 | Same ownership contract as 0018, consumed by shared quantised blocks |
| 0025 Multisequence pipeline | 21 | 6/7; 1,386 | Host-visible sequence boundaries and native recorded-pass slicing |
| 0079 Lost tier rebind | 7 | 5/6; 1,287 | Native failed-restore/rebind handling; correctness fix rather than plugin |
| 0026 Mixed multisequence pipeline | 10 | 4/4; 974 | Shared block slicing and matching recorded-pass identity |
| 0030 INT8 pipeline | 6 | 3/3; 933 | Shared pipeline execution for native rotated INT8 activation pairs |
| 0076 Tier kernels per rank | 6/5 | 2/4; 803 | Rank-aware native kernel resolution for tier copies, part of 0016’s upstream requirement |
| 0002 Remote expert hand-off | 42 | 8/10; 705 | Generic routed-expert execution backend and lifecycle/placement hooks |
| 0048 Custom KV ABI contract | 28 | 7/9; 551 | Native KV layout descriptor and associated architecture capability declarations |
| 0064 Weighted vocabulary head | 1 | 1/1; 548 | Native vocabulary partition support for weighted-head layouts |
| 0078 Fresh sessions reporting | 5 | 1/3; 523 | Native server endpoint freshness policy |
| 0070 Managed native entry | 14 | 2/4; 522 | Native pre-start admission, measured-plan and ready/stop lifecycle hooks |
| 0073 KV growth error status | 1 | 1/1; 321 | Upstream correctness fix: preserve device errors instead of treating them as KV pressure |
| 0010† Routing evidence | 10 | 2/2; 235 | Native routed-work observation and completion accounting |
| 0043† Protected expert statistics | 1 | 1/1; 231 | Native model-expert identity mapping in routing statistics |
| 0029 Per-rank VRAM split | 4 | 3/3; 43 | Native rank-local capacity planning |
| 0011 Plan memory/refit | 9 | 1/1; 1 | Typed plan observation and pre-allocation budget/refit hook |
| 0074 KV session capacity | 1 | 1/1; 1 | Native typed per-rank carved capacity and maximum-session reporting |


Status: The implemented purposes and target source areas are verified from the patch definitions. The proposed upstream hook designs are suspected solutions, not demonstrated implementations.

Several important distinctions prevent premature patch retirement:

* 0016: PLUGIN.md:309-349 supports hardware-specific kernel libraries but does not itself provide the complete heterogeneous rank-assignment and rank-specific selection contract BigCherry needs.
* 0002: Kernel plugins cannot independently implement host-side engine scheduling, weight ownership, remote-worker lifecycle or fault handling. The existing mailbox plugin already handles part of the operation-level implementation.
* 0048/0050: Native rad_kv_row_elems() does not describe all of BigCherry’s packed layouts. In unpatched 2.5.0, core/mem/kv.cpp:171 and core/runtime/kvbind.cpp:43 still derive storage from native dtype and logical head dimensions.
* 0020–0030: Native pipelining exists, and section 8 supports mixed decode/prefill execution. Neither establishes equivalent heterogeneous, multisequence and INT8 pipelining.
* 0036/0083: Both have consumers in current serving YAML. They are not dead diagnostic options.

### A3. Revised priority by upgrade exposure

Upstream lines changed across each patch’s affected files, 2.4.1 to 2.5.0:

| Patch | Upstream lines changed |
| --- | --- |
| 0054 FP8 attention | 18,942 |
| 0046 MoE rows | 17,125 |
| 0032 Duplex collective | 14,476 |
| 0033 Write-once collective | 14,476 |
| 0049 E4M3 attention | 14,271 |
| 0042 KV self-tests | 11,944 |
| 0012 Helper config | 11,583 |
| 0051 B16 kernels | 10,960 |
| 0053 V4 layouts | 10,240 |
| 0045 Route replay | 8,916 |
| 0082 KV method | 7,205 |
| 0083 Prefix publication | 6,574 |


These values overlap because different patches modify the same files.

The important finding is that the highest-churn patches are predominantly kernel and registration modifications, precisely the changes for which Radiance provides public extension points.

This is why I would now prioritize 0046, 0054, 0049 and the collective family over deleting large amounts of unrelated serving code.

### A4. Upgrade exposure outside the patch inventory

There is another significant source-maintenance burden that the 826-anchor figure misses.

| Component | Verified current implementation |
| --- | --- |
| libr3 | 17 active native .rw files and six general rewrite-rule lines |
| libr2 | Two active native .rw files and one general rewrite-rule line |
| Both | Rewritten upstream source trees, renamed registry exports and filtering wrappers |


Evidence:

* libr3/CMakeLists.txt:37-55: rewrites upstream libr4d.
* libr3/CMakeLists.txt:107-114: renames upstream exports and installs its own registry wrapper.
* libr2/CMakeLists.txt:39-51,83-87: corresponding implementation.
* PLUGIN.md:309-349: public hardware-specific kernel library contract.

Although both components use rad_add_plugin, they are not fully independent plugin implementations. Their source rewriting remains tightly coupled to upstream internals.

This should be a first-class RUM21 workstream.

Use upstream providers directly for the rows they support, and publish genuinely necessary BigCherry implementations as owned kernel rows. Avoid reproducing an entire upstream registry simply to expose a subset of kernels.

Whether every current optimized gfx1100/gfx1030 implementation can be migrated without performance loss remains unverified.

## B. Helpers reusing the engine

The current position is partial reuse, not yet a shared architecture.

#### Current execution structure

Engine:

* Native model blocks.
* Builder / Registry / Ctx.
* Kernel providers.

Helper:

* Private format selection.
* IQ8R/IQ2: native MoeQ.
* W4: private Runner.
* Native rows plus private kernels.

#### Required execution structure

Engine and remote transport both feed the shared Radiance routed-expert block, which owns declaration, weights, operations and execution. Both then use native selection, layout and tuning, followed by shared upstream and BigCherry optimized kernel plugins selected for actual hardware.

### B1. What remains duplicated

Paths in this table are relative to engines/radiance/components/, unless stated otherwise.

| Area | Current helper implementation | Native replacement |
| --- | --- | --- |
| Expert blocks | moe_remote_gpu.h:153-195,748-1157: private W4/FP8 execution | Shared MoeQ::declare/pass and native Ctx |
| Expert declaration | native_helper_executor.h:14-76: helper constructs its own wire buffers and activation choices | Shared routed-expert declaration derived from the engine graph |
| Weight-source discovery | moe_remote_gpu.h:1349-1372: representative layer-0/expert-0 metadata and name-based projection selection | Actual native declared Program, WeightInfo and weight-source metadata |
| GEMM | moe_lane_gemm.h: eight private kernel definitions | Eligible moe_gemm_q, moe_gemm_q_mod4 and GGML provider rows |
| Activation processing | moe_lane_front.h, moe_lane_quant.h | Native quantisation and gated quantisation operations |
| Routing/scatter/reduction | moe_lane_front.h, moe_lane_reduce.h, mailbox arithmetic | moe_scatter_inv, moe_gather_inv, moe_gather, where ordering and output semantics agree |
| Plugin loading | moe_remote_gpu.h:1579-1665: private dlopen, two-library naming rules, row-name lookup | Native Registry and configured provider hierarchy |
| Format admission | moe_backend.h:97-193, serving/experts.cpp:30-156, archs.yaml | Native graph declarations and selector eligibility |
| Layout sizing | Runner::plan_weight, private format byte calculations | Native provider layout, declared weight extents and WeightInfo |
| Loading | Runner::upload_weight, helper-specific plane handling | Native plan_container_weight, RelayoutPool, sweep_container |
| Tuning | rad46_rows_policy.h, select_gemv, helper switches | Native constraints, tunables, tune_valid and tuning cache |
| Queue execution | Private HIP lane launches versus native helper streams | Native Ctx, RadStream and event lifecycle |
| Memory planning | Helper weight/scratch estimates and worker footprint checks | Native declared layout and arena sizes, integrated into physical admission |


These duplications are verified in the current source. Some already call native primitives internally, but still independently decide which primitives to call and how to configure them.

That distinction is central to the owner’s objective.

### B2. The engine-side changes with greatest shared benefit

#### 1. A reusable routed-expert execution boundary

The engine and helper must consume the same native block implementation.

The appropriate generic boundary would expose the expert execution portion of MoeQ, separating it from:

* Router ownership.
* Shared/protected expert handling.
* Remote transport.
* Final TP and residual integration.

The helper should supply external routes and resident weight bindings, not reconstruct the expert graph using its own format decisions.

The existing NativeHelperExecutor is useful progress, but currently constructs activation buffers and operand types itself. It is not yet entirely driven by the original engine declaration.

Result: Adding support for a native expert activation, gated operation or weight layout would improve both roles without requiring a new helper branch.

#### 2. Native weight-table binding

The current managed issue limitation around device-selected rank-3 pointer tables is a real obstacle.

Provide the smallest generic native binding facility capable of consuming those tables, while preserving the helper’s prequeued route execution.

Do not force the helper to round-trip through the host for each layer simply to use the native executor. That could sacrifice the performance the migration is meant to preserve.

Result: Improvements in native weight-table GEMM, scheduling and residency become available to the helper without changing its launch implementation.

#### 3. Shared provider selection and tuning

Both roles must load eligible kernel providers through the same registry rules.

Currently the IQ8R path still searches for moe_gemm_i8a8 by name (moe_remote_gpu.h:165-173). The other private paths perform similar explicit lookup.

Replace those decisions with declared operations, geometry, native constraints and measured tunables.

A useful existing example is bc-iqr: optimized arithmetic published as provider rows rather than requiring a separate model execution path.

Result: An improved plugin row can be selected by both engine and helper without either having to name its implementation.

Radiance uses provider precedence and constraints, not an automatic competition between all installed kernels. Provider hierarchy and measurements must therefore remain correctly configured.

#### 4. One native selected-weight materializer

RUM14 is important for this objective, not simply for removing loader lines.

Native Engine::load_weights and Engine::refill_weights already share the container planner, relayout pool and sweep implementation. The remaining requirement is a reusable selection/destination boundary for externally owned resident weights.

Result: Changes to native relayout, weight staging, plane representation and loading performance reach helpers through the same implementation.

### B3. What should remain BigCherry-owned

Not everything should be forced through a kernel plugin.

Keep the heterogeneous helper transport, ownership protocol, worker lifecycle, generation/epoch publication, physical resource accounting and exact-once integration where no native equivalent exists.

The helper should reuse the engine’s compute execution and memory contracts, not run an unnecessary second full request scheduler or HTTP serving engine.

Likewise, the helper may need different kernel rows for different cards. Shared execution means the same declaration and selection mechanism, not necessarily identical device code on every architecture.

## C. Revised programme

### C1. Execution order against the owner’s primary objectives

| Priority | Work package | Why it comes here |
| --- | --- | --- |
| 1 | RUM26/25: shared W4 kernel rows and native executor integration; retire 0046’s obsolete FP8 weight path | Directly aligns engine and helper; removes a high-churn kernel patch |
| 2 | RUM26: native registry, declared operand binding, tuning; retire 0012 and private selection | Makes future kernel improvements flow to both roles |
| 3 | RUM14: shared selected-weight loading | Makes native layout and loading enhancements flow to both roles |
| 4 | RUM21: 0054, 0049, 0051/0052/0053 kernel-row migration | Removes modifications to the highest-churn upstream attention files |
| 5 | RUM21: collective provider consolidation, 0017/0021/0024/0032/0033 | Uses native collective extension contract; removes cross-library implementation duplication |
| 6 | RUM21: libr3/libr2 rewrite and registry contraction | Addresses upgrade maintenance not captured in patch-anchor counts |
| 7 | RUM26/21: upstream routed-expert, heterogeneous-rank and KV-layout hooks | Removes the largest unavoidable architectural integration barriers |
| 8 | RUM21: diagnostic dispositions and native tuning cleanup | Retires unnecessary maintained patch surfaces |
| 9 | RUM20/21: native serving lifecycle, planning and scheduler contraction | Reuses native host facilities without inventing parallel frameworks |
| 10 | Remaining optional capabilities | Only after demonstrated need; not migration prerequisites |


RUM17/22 model qualification and RUM28 performance recovery run alongside the relevant changes.

With two implementers, one should own shared helper execution and materialisation, while the GPU-capable implementer qualifies provider migrations and preserves the performance baseline. Avoid simultaneous changes to the same kernel family during A/B measurements.

### C2. Three programme measures

These replace the previous arbitrary source-line reduction target as primary acceptance measures.

#### Measure 1: Direct upstream modification exposure

| Metric | Current | First-stage target |
| --- | --- | --- |
| Standard production upstream anchors | 669 | 530 |
| Standard production upstream files | 94 | 72 |
| All compositions upstream anchors | 794 | 579 |
| All compositions upstream files | 103 | 73 |


The first measure is calculated from the candidate patch-file removals in A1: 139 standard-production upstream anchors and 215 across the union. The distinct-file targets account for files still touched by other patches.

These are conditional first-stage targets. They include proposed diagnostic retirement and do not subtract any newly needed core hook anchors. They must not be used to justify unsafe removal.

#### Measure 2: Provider coupling to upstream implementation

* Current: 19 active native rewrite files.
* Architectural target: zero direct upstream implementation rewrites.
* Also eliminate renamed upstream registry wrappers where native provider registration can replace them.

#### Measure 3: Shared native helper execution coverage

* Current: two of three live expert formats using native blocks.
* Target: three of three live expert formats through one shared path.
* IQ8R and IQ2 currently native; W4 remains private. Retired block-FP8 is excluded.

The stronger final acceptance is:

* Zero direct kernel implementation or registry patches where public extensions suffice.
* Every residual core edit has a specific missing upstream facility.
* Zero private helper arithmetic selection and launch implementation.
* An enhancement to an eligible shared engine block or kernel provider requires no helper source change.

Measure these using existing source diffs, footprint reporting and native declarations. No new gating or fingerprinting machinery is required.

### C3. Replacement plan text

### RUM16 — Master objectives

**Steps**

1. Prefer Radiance’s documented kernel, architecture, quantiser, layout, lifecycle and tuning extensions over modifying upstream implementation.
2. Make engine and helper expert execution consume the same native block declarations, operations, selector, layouts, materialisation and kernel providers through RUM26 and RUM14.
3. Migrate upstream kernel and registry patches to owned plugin rows through RUM21. Reduce unavoidable core changes to minimal generic hooks and propose those facilities upstream.
4. Remove implementation made redundant by native adoption. Qualify the four required models and preserve Flash-Next handcrafted-baseline performance.

**Acceptance criteria**

* No direct upstream kernel or registry modifications remain where the public extension contract can express the required behaviour.
* Every retained core modification names the missing native facility and why an existing extension cannot replace it.
* Engine and helpers benefit from shared expert-block and provider enhancements without separate helper implementation changes.
* Upstream modification exposure and source rewriting decrease against the recorded 2.5.0 baseline.
* All four required models serve on Radiance, with Flash-Next no slower than its handcrafted baseline.
* No new compatibility framework, duplicate selector, loader, scheduler or version/digest tracking.

### RUM21 — Upstream modification contraction

**Steps**

1. Classify every maintained patch as wholly extensible, partly extensible, necessary core change or retirement candidate.
2. Prioritize kernel and registration changes by affected upstream file churn, beginning with 0046, 0054, 0049, the packed-KV kernel families and the exact collective family.
3. Publish implementations through existing Radiance plugin facilities: operation schemas, kernel constraints, instance lifecycle, scratch, layout, relayout, operand shape and tunables.
4. Replace libr3/libr2 upstream source rewrites and renamed registry wrappers with native provider reuse and owned kernel rows wherever qualified.
5. For necessary shared-block, scheduler, memory, lifecycle and heterogeneous-rank changes, specify the smallest generic upstream facility that would remove the dependency. Do not fork an existing architecture merely to eliminate patch anchors.
6. Retire obsolete diagnostics and implementations after checking current consumers.

**Acceptance criteria**

* No direct upstream kernel implementation or registry patch is retained solely for registering or selecting a BigCherry kernel.
* First-stage exposure targets: 530 direct upstream anchors across 72 files in standard production; 579 across 73 files in the composition union, subject to verified migration eligibility.
* Native provider source rewrites and registry wrappers are eliminated wherever public extensions can provide equivalent functionality.
* Remaining core patches have explicit upstream hook proposals or documented reasons for retention.
* Existing correctness and performance requirements remain satisfied. No additional framework or release-gating subsystem is introduced.

### RUM26 — Engine-driven helpers

**Steps**

1. Preserve the handcrafted Flash-Next performance baseline. Delete retired block-FP8 expert-weight execution while retaining live E4M3 activation, scale and cache contracts.
2. Publish winning W4 many-row and small-row implementations as Radiance kernel rows, with native constraints and measured tunables.
3. Use one shared routed-expert block declaration and execution implementation for engine and helpers. Derive operand types, geometry, expert forms, layout and required operations from the native graph.
4. Resolve all helper operations through the native registry. Remove private row-name lookup, format capability lists, kernel switches and helper-specific tuning.
5. Reuse native selected-weight materialisation and residency through RUM14. Provide only the minimum generic device-table binding or externally owned weight boundary missing from the current engine.
6. Replace duplicated quantisation, scatter, gather and reduction arithmetic with native operations or shared plugin rows where semantics match.
7. Reduce the hand-off patch to necessary transport, ownership, placement and lifecycle hooks. Delete the superseded private execution path.

**Acceptance criteria**

* W4NL64, IQ8R and IQ2 execute through the same native expert-block and kernel-selection mechanism.
* An eligible improvement to a shared native block, kernel row, layout or loader is available to both roles without helper source changes.
* Unsupported declarations refuse through native eligibility, rather than a separate helper format registry.
* No private expert arithmetic dispatcher or duplicate loader remains.
* All four target models serve successfully on Radiance.
* Flash-Next matches the handcrafted baseline, including end-to-end and per-step host performance.
* Remote transport, exact-once ownership, numerical behaviour and lifecycle safety remain intact.

## Overall recommendation

The work should be judged primarily by extension-point adoption and shared engine implementation, not by net lines deleted.

The most important test of whether the programme has succeeded is straightforward: after the migration, when someone improves an eligible Radiance MoE kernel, activation operation, weight layout or loading path, do they need to separately modify BigCherry’s helper?

Today, in several cases, they still do.

RUM26 should eliminate that requirement. RUM21 should eliminate the upstream source-edit burden associated with supplying BigCherry’s optimized kernels. RUM16 should measure both outcomes.

## Review limitations

This review was read-only. No tests, builds, servers, GPU workloads, patch applications or repository edits were performed.

I inspected all 49 composed patch definitions, extracted their file-level anchor counts, examined the relevant implementation areas and compared the actual upstream Git tags. The vendor working tree contains composed modifications, so upstream capability comparisons were made against v2.5.0 rather than treating that working tree as vanilla upstream.

I did not prove every proposed plugin migration at the operand and device-execution level, exhaustively trace all diagnostic consumers, or establish that every libr3/libr2 rewrite is replaceable without performance loss. Those remain qualification tasks. The classifications and numerical targets distinguish those proposed migrations from verified current source facts.
