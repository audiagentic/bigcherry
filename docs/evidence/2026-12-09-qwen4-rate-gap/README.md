# ENG11 — Qwen4 DFlash2 managed rate gap (2026-12-09)

## Executive finding

A matched fresh run reproduced the previously reported decode-rate gap: the historical private engine ran at **200.225 generated tok/s (13.1976 ms/pure-decode step)** while the managed prequeue-ON engine ran at **177.717 tok/s (14.8691 ms/step)**. The difference was **1.6715 ms/step**, approximately **322.6 ms over 193 decode steps**. Both produced the same 512 token IDs and had 193 pure-decode steps, 579 proposals and 317 accepted draft tokens, with no mixed steps.

The actionable runtime difference is **initial owner-map graph pruning**. The historical plugin records which MoE layers contain any helper-owned expert (5/40 layers), then declines to declare remote mailbox operators in the other 35 layers. The managed plugin had lost its `layer_needed` callback and declared remote operators on all 40 layers. Direct fresh `/graph` captures prove 2,091 historical vs 2,231 managed graph nodes, including **+70 `moe_mailbox_publish`, +35 `moe_mailbox_add`, +35 `moe_mailbox_inject`**. Whether these nodes account for the entire 1.6715 ms/step requires the controlled A/B below.

## Run comparability and timings

| Property | Historical private | Managed prequeue ON |
| --- | --- | --- |
| Target input | Same 459-token actual prompt from 256-word, seed-7 prompt generator | Same |
| Output | 512 IDs; hash recorded in `measurements.json` | Identical IDs and hash |
| Pure decode | 193 steps, 510 tokens, 579 proposed, 317 accepted | Identical |
| Mean decode ms/step | 13.1976 | 14.8691 |
| Pure-decode generated tok/s | 200.225 | 177.717 |
| Prefill | 1 step, 459 tokens, **125.602 ms** | 1 step, 459 tokens, **130.604 ms** |
| Remote MoE graph layers | 5/40 | 40/40 |
| Graph node total | 2,091 | 2,231 |
| Registered libr3moe graph band selections | 20 | 160 |

Prefill is shown separately; it is not included in the pure-decode rate. These are one-shot measurements rather than a statistical distribution. Historical and managed services ran serially under separate short GPU leases, on ports 18408 and 18409, and each stopped cleanly.

Earlier recorded baseline (not mixed with these fresh numbers): managed prequeue ON 177.630 tok/s (14.8763 ms/step), OFF 162.886 (16.2230 ms/step), historical 200.229 (13.1974 ms/step). The native prequeue thus has a separately demonstrated approximately 1.35 ms/step benefit over OFF.

## Input and build comparison

- **Model/config/heat/layout/depth:** same model file, 2 engine ranks plus one head helper, expert ownership digest, helper heat input, DFlash2 depth 3, production profile, runtime settings, and maximum output. Native YAML differences are the run port and nonsemantic formatting.
- **Kernel library declaration order:** `libbciqr,libr3d-bc,libr3,libr3moe,libref` in both. Graph plugin registry additionally includes transitive/common libraries. Both graph captures select `libr3` for 80 bands and `libr3_generic` for 493; historical `libr3d-bc` registers 125 kernels vs managed 131, and `libr3` registers 605 vs managed 591. The owned plugin in the historical build was compiled against upstream 63965a4e; the managed source uses the same pinned upstream revision but later integrated patches and changed kernel registrations. This prevents claiming binary identity.
- **Selected graph bands:** historic all-reduce exact two-rank `ar_oneshot_2rank_exact_host_bc`, managed unsuffixed `ar_oneshot_2rank_exact_host`; historical host-collective `ar_hc_write_host_bc` and `ar_gather_hc_write_host_bc` similarly have unsuffixed counterparts. The unmanaged v. managed MoE mailbox difference is the only measured graph **node-count** difference (140 extra nodes); other band and registered-row differences remain potential contributors.
- **Helper flags/behaviour:** both active native IQ8R M16 prequeue, lanes 0/1 with 16 rows, 1,024 entries and 692,232 bytes of static device tables. The managed build is `R3MOE_NATIVE_PREQUEUE=ON`, Release/-O3, with the same GCC 14.2/ROCm 7.2.4 toolchain family as the historical runtime. Private helper build provenance does not fully enumerate every effective CMake flag; equality of all compiler flags is therefore not asserted.
- **Launch environment, power, affinity:** session process environment differs only in the expected `RADIANCE_HOME` path; engine argv differs only in executable path. Both request the `default` power profile; the power-admission records have no material profile difference. No explicit per-run CPU/NUMA pin changes were present. Observed idle power snapshot differed by 1 W; active clocks and NUMA locality were not profiled, so these factors cannot be fully ruled out.
- **Engine patches:** both use the same native device-table/whole-expert experiment and remote handoff setup, but the historical private runtime has a `layer_needed` extension-point callback and graph builder check absent from the original managed `rad0002_moe_remote_handoff` and component. Other private source modifications are not fully described by the historical build metadata, and no byte-identical patch-set claim is made.

## Managed remedy: opt-in initial owner-map graph pruning

Default-off build option `R3MOE_LAYER_GRAPH_PRUNE` and experimental build recipe `qwen4-native-prequeue-graph-prune`. It restores the historical per-layer graph predicate on the managed remote-MoE extension point, **only** when there is exactly one helper, no histogram/shadow/mask-only diagnostics, and no bootstrap helper fault. The mask is frozen from the initial owner map after helper registration. Missing/invalid layer data conservatively retains the mailbox graph. With option OFF the mask is empty, preserving all layers and avoiding per-step overhead.

Card-free test: `r3_layer_map_wait_test` exercises all-local layers, one remote-owned layer, immutability, invalid slot and unknown-layer conservatism; PASS. Repository `patch-lint` PASS (pre-existing anchor warnings). An isolated managed build with the opt-in recipe was started for A/B; measured results follow.

## Controlled A/B — not yet valid

The default-off source change built successfully from the managed engine recipe
`build.qwen4-native-prequeue-graph-prune` with the
`qwen4-whole-expert-device-tables` experiment. CMake recorded
`R3MOE_LAYER_GRAPH_PRUNE=ON`. The engine and plugin agree on the new
extension-point vtable, and startup printed **remote graph layers 5/40**.
However, there is **no valid post-change throughput measurement**:

1. An isolated hybrid (baseline managed kernels/helper; newly compiled engine,
   Qwen4 architecture and MoE plugin) selected only 20 mailbox bands but
   its engine exited during the serving health gate, before measurement.
2. The full candidate build lacked the older `libr3` library, which the
   matched baseline still explicitly selects. Its engine refused 80
   reference-only operations during the measurement-planner gate.
3. A scratch copy of the full candidate with the prior baseline's `libr3`
   library restored loaded and selected 5/40 remote layers, but **failed the
   serving start canary**: the prompt “The capital of France is” produced
   repeated “Explains” instead of Paris. The gate correctly refused to serve.
   No timed decode or output-ID parity claim is possible.

These failures prevent assigning the 1.6715 ms/step shortfall quantitatively
to pruning. The 140 extra mailbox nodes are a directly confirmed
*structural* cause candidate, **not an isolated measured cost**.
The library/engine composition also changed during the managed rebuild;
it is not a valid single-variable A/B. The experiment must remain OFF and
must not be promoted or merged as a demonstrated speedup. A future test
needs a consistent production build with the same library set,
pass the serving canary and exact output-ID/logprob parity gate, and
then compare short decode profiles with pruning OFF/ON. Any per-op GPU
attribution remains unmeasured; no profiler trace has been represented as
one.

## Reproduction and limitations

Card-free verification: compile/run `r3_layer_map_wait_test` using the
managed MoE component's CMake target; repository `patch-lint` passed.
The opt-in build can be selected by
`build --lane radiance:qwen4-native-prequeue-graph-prune:linux-radiance --experiment qwen4-whole-expert-device-tables`.
The matching ON and historical runs are normalized in
`measurements.json`, including output-ID digest, graph node counts and
selected library bands. The failed candidates have **no** throughput
row, intentionally. The full candidate build succeeded, but startup/canary
failure is distinct from build success.

No simultaneous per-op trace of both runtimes was collected: baseline
comparison and graph/kernel selection were cheaper and first exposed the
unaccounted graph nodes. CPU affinity is `auto`; live CPU scheduling,
power clocks, and exact private build flags are not individually instrumented.

## RCS29 Qwen4 migration and matched-build continuation (2026-12-09)

This continuation first merged `origin/main` normally (`4059f253d`),
including the intentional RCS29 retirement of `libr3`. It neither restores
the retired component nor copies its library into the managed runtime.

The archived **historical** debug graph has exactly 80 selected `libr3`
device bands; all 80 are `moe_gemm_q` with row `moe_gemm_i8a8`. RCS29's
original shipped-configuration survey had classified this row and its
`_mod4` sibling as unused. The ENG11 IQ8R DFlash2 graph is additional
evidence, so both now live in `libr3d-bc` under the explicit names
`moe_gemm_i8a8_bc` and `moe_gemm_i8a8_mod4_bc`, using the existing
pinned upstream `r4d_moe.hip` launchers and gfx1100 shim. No fallback to
`libr3` is permitted. The previously maintained Qwen4 four-arm generator
already emitted the production kernel order
`libbciqr,libr3d-bc,libr3moe,libref`; its test now asserts that order
and forbids the retired library.

The pinned upstream descriptor fixture was expanded for both newly live
rows and the extractor now handles the upstream macro's omitted optional
unrelayout argument. With the pinned source enabled, **9/9** focused
descriptor/chain tests passed; **2/2** Qwen4 arm generator tests passed.
The prequeue-ON graph-prune build compiled successfully from the merged
managed source with `R3MOE_NATIVE_PREQUEUE=ON` and
`R3MOE_LAYER_GRAPH_PRUNE=ON` (build-plan
`76fb12e6a7493065e11b3ea62ba81ea2`). A separate
prequeue-ON/prune-OFF build is required because
`R3MOE_LAYER_GRAPH_PRUNE` is currently a **compile-time** CMake option.
There is no runtime toggle in this source; calling two flag variants an
identical binary would be incorrect. The matched builds share one commit,
one pinned source, and all other declared experiment options.

This component migration is independently source- and build-verified.
A successful build alone is **not** proof of post-retirement debug-graph
coverage, request parity, or a pruning speedup. Qualification still
requires leased hardware canary, all graph bands resolved, the selected
replacement rows recorded, 459-input/512-output depth-3 ABBA requests,
identical chosen IDs and numerical top-20 logprobs, and decode/prefill
reported separately. No residual cost is assigned to a kernel without
a timing profile. The pre-existing 5/40-versus-40/40 graph observation
remains structural, not a validated savings measurement.

Card-free repository `patch-lint` was attempted but the test interpreter
has no PyYAML dependency (`ModuleNotFoundError: No module named 'yaml'`);
that command is **not** counted as a pass.

### Hardware probe after migration (pruning ON; failed safety gate)

The compiled managed build (prequeue ON, pruning ON) was started
under an exclusive short GPU lease, with the fresh RCS29-safe kernel
order and the exact intended owner-map digest. Both engine ranks loaded,
and the engine reported `libr3moe: remote graph layers 5/40`, 2,091
declared graph ops and selected kernel bands comprising
`libgeneric_gfx11` (493), `libr3d-bc` (2,641) and
`libr3moe` (20), with `libref` host coverage; **`libr3` was not
loaded**. The historical missing-80-device-row planner refusal did
not recur. The archived 80 old bands all have the exact nine i8a8
row constraints, priority 50, and scratch/layout/op-shape hooks now
declared by `libr3d-bc` (pinned descriptor test).

**The startup canary FAILED**: instead of answering the France capital
with Paris, it generated repeated `Explains` tokens. The serving gate
exited with code 96 before exposing the `/graph` endpoint or accepting
timed requests. Therefore the new graph node count and row registration
are evidence of *admission*, not of correct execution. There are no
valid chosen-ID/top-20 parity results, prefill/decode times or ABBA for
this build. A prune-OFF build with the same patched source and
kernel migration is the next isolation check. The earlier failed
scratch candidate with a restored retired library showed the same
canary symptom, so that attempt is not proof the newly registered row
alone caused the corruption.

### Pruning OFF result and isolated single-plugin regression

Both opt-in prequeue configurations compiled from the **same managed
source commit** and the same Qwen4 device-table experiment:
`qwen4-native-prequeue` (pruning OFF, plan
`2dae7b6d4c97ea13c84a73e8a7371629`) and
`qwen4-native-prequeue-graph-prune` (pruning ON, plan
`76fb12e6a7493065e11b3ea62ba81ea2`). Their build options differ
only in `R3MOE_LAYER_GRAPH_PRUNE`; native prequeue is ON in both.
Binary SHA256 comparison of the full runtime found every helper,
architecture, generic/other kernel library, and quantizer identical.
Two DSOs differed: `libr3d-bc.so` (unintended build-byte difference)
and `libr3moe.so` (expected compile-time pruning switch). Consequently
direct comparisons between the two build directories alone cannot
be called a strict identical-binary single-variable experiment.

A **same-base runtime isolation** was therefore prepared in an
independent scratch assembly: it used the successful pruning-OFF
runtime and **all** its executable/kernel/helper binaries unchanged,
except replacing **only `libr3moe.so`** with the pruning-ON DSO. The
entrypoint executables were copied into the assembly so loader realpath
resolution could not redirect to the base's OFF plugin. The first
symlink-entrypoint trial resolved the OFF plugin and was excluded
(the full graph still had 160 mailbox bands). The corrected single-DSO
trial verified `libr3moe: remote graph layers 5/40` and 20 mailbox
bands in the engine log, then failed the **same Paris canary** with
repeated `Explains` output and exited code 96. This isolates the
correctness failure to the **pruning-enabled MoE component and its
graph declaration contract**, not to the replacement `libr3d-bc`
binary or kernel-row migration. The artifact is diagnostic, not a
qualified speedup.

**Pruning OFF, with retired `libr3` fully absent, passed** the start
canary and served a 459-token prompt and 512-token depth-3 response.
The collected `/graph` selected exactly **80**
`libr3d-bc/moe_gemm_i8a8_bc` device bands (replacing the old 80
`libr3/moe_gemm_i8a8` winners), with **zero missing device/host
selection bands**. The graph has 2,231 ordered nodes, including
80 `moe_mailbox_publish`, 40 `moe_mailbox_add`, and 40
`moe_mailbox_inject` nodes. All 512 chosen IDs, chosen-token logprobs,
top-20 candidate IDs and their numeric logprobs are **exactly identical**
to the historical reference at every position. Work is unchanged:
193 pure decode steps, 579 proposed and 317 accepted drafts.

| Metric | Historical private pruning ON | Managed pruning OFF, prequeue ON |
| --- | ---: | ---: |
| Pure decode tok/s | 200.225 | **177.604** |
| Mean decode ms/step | 13.1976 | **14.8785** |
| Pure decode total | 2.547131 s | **2.871552 s** |
| Prefill | 125.602 ms | **129.568 ms** |
| Decode steps | 193 | **193** |
| Graph remote layers | 5 of 40 | **40 of 40** |
| Graph mailbox selections | 20 | **160** |

The remaining historical-to-managed difference under pruning OFF is
**1.6809 ms/pure-decode step** (324.421 ms over 193 steps); prefill
differs by **3.966 ms** separately. Its partition among the extra
140 mailbox graph nodes, named kernels (including the migrated
`moe_gemm_i8a8_bc` and host-collective selections), and helper
prequeue timing is **not measured**. An unsafe pruning-ON result
cannot be timed or used to infer any part of that cost. A GPU
per-op/step profile and a fix to the layer-needed declaration contract
are still necessary. **Do not promote graph pruning.** The feature
stays explicitly opt-in/default OFF; its presence in a recipe is
not runtime qualification. There is no valid four-arm ABBA because
both pruning-ON starts fail the mandatory safety canary.

The card-free `r3_layer_map_wait_test` passed again; it covers the
owner-mask rules but demonstrably does not prove graph dataflow/output
correctness. This is a missing integration-contract test, not evidence
that the canary may be ignored.

### Named winner differences still needing a timed profile

A device/host-band multiset diff of the two captured `/graph` files
(historical pruning ON versus managed pruning OFF) confirms the retired
`moe_gemm_i8a8` 80 -> `moe_gemm_i8a8_bc` 80 migration and
names **additional changes** worth profiling. The managed graph has
416 reported device selections of
`libr3d-bc/gemm_i8a8_nt_m16_bc` for `gemm_nt_q` and
417 host-side `libref/ref_gemm_nt_q` selections not present as
selected bands in the older graph. For `all_reduce`, 163 reported
historical `ar_oneshot_2rank_exact_host_bc` selections correspond
to 245 managed `ar_oneshot_2rank_exact_host` selections plus
82 new `ref_all_reduce` host bands. The 80 `ar_hc_write`,
40 `ar_gather_hc_write` and 3 `all_gather` selections use
unsuffixed names in the managed library rather than the historical
`_bc` forms. The 493 former `libr3_generic` device selections
are reported under `libgeneric_gfx11` with the same per-op kernel
names. Separately, the expected 140 additional mailbox nodes appear
only in the non-pruned graph.

Counts refer to **selected graph-band descriptors, not executed GPU
time or necessarily one launch per band**. The historical/managed
graphs have different reporting/row libraries and different pruning
states. No causal division of the 1.6809 ms/step residual between
these candidates and helper wait time is supported without a
matched per-op step trace. The single-DSO canary regression must
be fixed before timing the pruning-ON path.

## Outcome

The owner-map graph pruning tried here gave a wrong canary answer with only libr3moe swapped, so its code was removed. The libr3d-bc int8 MoE rows stay.


## Corrected follow-up, 9 December 2026: measured cause and parity-safe graph-pruning fix

This section supersedes the preceding Outcome (the earlier incomplete pruning attempt was reverted because it corrupted the startup canary). In code commit aac42379a, the native prequeue plus opt-in owner-map graph pruning was restored and the missing per-layer HyperConn reducing-write contract fixed. The full managed experimental build passed, plan f267a8a3a01aed5fd3e2726c2c2258fd. The shipped managed kernels use libr3d-bc exclusively for the formerly retired libr3 rows; there is no retired libr3 in the managed runs.

### Measured root cause

Exactly 5 of the model's 40 MoE layers contain helper-owned experts. The historical private runtime freezes that owner map after helper registration and declines to declare remote mailbox nodes for the 35 local-only layers. The previously managed build did declare those remote operators across all 40 layers. The resulting graph was 2,231 nodes rather than 2,091: 70 unnecessary moe_mailbox_publish nodes, 35 unnecessary moe_mailbox_add nodes and 35 unnecessary moe_mailbox_inject nodes.

With the corrected managed code and the same 459-token prompt/512-token output/d3 workload, ABBA measured the two unpruned arms at 14.8968 ms/pure-decode step (mean 177.387 generated tok/s); the two fully rebuilt pruned arms at 13.2019 ms/step (mean 200.160 tok/s). The recovered cost is 1.6949 ms per decode step, effectively the entire previously observed 1.6809 ms/step gap. The fresh historical controls averaged 13.2101 ms/step (199.911 tok/s), demonstrating the full managed rebuild is within run spread of the historical 200.225 tok/s reference. The H1 control used 194 decode steps/318 accepted tokens; H2 matches the 193 steps/317 accepted tokens of every managed ABBA arm. A separate scratch hybrid using the fixed managed engine and MoE plugin with previously validated managed kernels independently achieved 200.041 and 199.877 tok/s, but those hybrid results are diagnostic, not the packaged-build qualification.

### Root-cause source comparison and fix

- Graph builder and ownership: the matching private 200 tok/s serving proof snapshot was prequeue-serving-proof-src; the comparison also checked the composed managed graph sources. The native MoE generation now supplies layer_needed to the graph builder. Both BcMoeRemote::declare_publish and BcMoeRemote::declare query the frozen initial helper owner map. Absence, invalid layer data, multi-helper, failed bootstrap and diagnostic modes are conservative (retain mailbox). The option R3MOE_LAYER_GRAPH_PRUNE is compile-time and default OFF; no per-step owner-map lookup is introduced. The historical moe_remote_hook.cpp differs from managed predominantly in comments and opt-in guards; owner-map and layer-needed semantics now match.
- Residual add and inject: the earlier broken port removed the mailbox from a local-only layer but still evaluated HyperConn::takes_ar from a global remote-wanted flag. That skipped the local layer's normal reducing gather/all-reduce and produced the repeated Explains startup-canary corruption. HyperConn::GatherSrc now carries the source-specific bc_remote_layer flag, set from actual mlp.bc_remote.publish in the MTP graph and lay.mlp.bc_remote.publish in the Qwen4 trunk. The function bc_moe_remote_hc_open requires that flag. Thus pruned local layers retain their full reducing write, while remote layers retain the block-owned or fused reducing/inject path exactly as before.
- Mailbox publish, collect and sequence: moe_mailbox_ops.hip, moe_mailbox_plugin.cpp and moe_remote_shm.h are text-identical to the matching private historical proof source. Native helper-side worker_generation_tables.h, worker_residency.h, worker_segment.h, worker_topology_v26.h, worker_queue_warm.h and worker_epoch.h also match exactly. Native executor/lane differences concern the managed prequeue generation pin and enqueue contracts, not per-layer ownership/sequence skipping. No helper-side map or sequence-number protocol change is required.
- Binary isolation: replacing only the managed unpruned helper with the historical helper gave 177.271 tok/s, ruling out the helper executable as the source of the ~1.7 ms gap. Swapping historical engine, Qwen4 arch and MoE plugin requires an incompatible native inspector protocol and the retired kernel topology, so this assembly was rejected before timing. Swapping only the historical libr3d-bc DSO produced op has no declared schema and was also excluded from any timed claim. Neither invalid swap was used as speedup evidence.
- Named collective rows: the former _bc exact collective row names ar_oneshot_2rank_exact_host_bc, ar_hc_write_host_bc and ar_gather_hc_write_host_bc were intentionally renamed to their unsuffixed upstream-compatible equivalents. They retain the underlying kernel, launch and priority rules in collectives_rows.cpp. The fixed managed build achieved ~200 tok/s while using those current rows, so their names do not explain any remaining measurable gap. All 80 MoE GEMM rows in the managed graph are libr3d-bc/moe_gemm_i8a8_bc, no retired libr3 selections.

### Final ABBA and correctness

Order: M1 (unpruned managed), F1 (fully rebuilt pruned managed), F2 (same fully rebuilt pruned managed), M2 (unpruned managed). H1 and H2 are historical controls, with additional PRE and P1 fixed-managed hybrid diagnostic repeats and SW1 the helper swap. Every GPU action had an independently acquired short lease; no managed arm used libr3, and each runner stopped its own processes. Each run passed the startup canary and the 459-token prompt / 512-token output DFlash2 depth-3 gate. For every position, chosen output token IDs, chosen logprobs, top-20 candidate IDs, and all top-20 numeric logprobs are identical to the historical reference, with no mixed steps. Chosen-ID SHA256 is d931ae5cf331e1ae3c008fb3618de9b5066bdec94a496d4af47bfe32b01d1570. Prefill time is reported separately from pure decode.

| Arm | Remote layers | Decode tok/s | Decode ms/step | Prefill ms | Decode steps | Draft proposed/accepted | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| M1 | 40/40 | 177.320 | 14.9023 | 129.204 | 193 | 579/317 | exact |
| F1 | 5/40 | 200.188 | 13.2000 | 127.089 | 193 | 579/317 | exact |
| F2 | 5/40 | 200.132 | 13.2037 | 126.402 | 193 | 579/317 | exact |
| M2 | 40/40 | 177.453 | 14.8912 | 130.555 | 193 | 579/317 | exact |
| H1 | 5/40 | 199.947 | 13.1994 | 125.800 | 194 | 582/318 | exact |
| H2 | 5/40 | 199.875 | 13.2207 | 125.798 | 193 | 579/317 | exact |
| PRE | 5/40 | 200.041 | 13.2097 | 126.160 | 193 | 579/317 | exact |
| P1 | 5/40 | 199.877 | 13.2205 | 126.374 | 193 | 579/317 | exact |
| SW1 | 40/40 | 177.271 | 14.8878 | 129.093 | 194 | 582/318 | exact |

### Tests and disposition

The patch regression test compiles and executes the actual composed C++ HyperConn and remote policy predicates at both fused and unfused token counts, guarding the local-only reducing write that the earlier port dropped. Eight rad0002 patch tests, the compiled r3_layer_map_wait_test, two combined Qwen4 experiment tests, three environment-settings tests and repository patch-lint all passed (existing unrelated anchor warnings). Exact structured per-run measurements without host paths are in measurements-gap-fix.json.

Retain owner-map graph pruning as an explicitly opt-in, default-OFF experimental managed recipe. The measured performance gap has been closed with exact output parity; this does not itself imply production promotion.
