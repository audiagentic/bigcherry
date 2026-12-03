# RUM19 F0 — lane and row preservation register v2

Independently checked documentation candidate, 2026-12-03; review RV4953. This is a static preservation
inventory, not F0 baseline freeze, H3/H5 acceptance or device qualification. Numerical, scheduling,
selection and performance parity remain UNKNOWN wherever no admitted comparison is supplied.

Derived from the corrected external lane/row draft; v1, A2/A3 reports and original corrected drafts are
preserved outside this publication. Historical audit labels below identify earlier repairs, not new
verification by those authors. See [independent verification](register-v2-verification.md) for the direct
source checks, source digests and remaining limits, and [A2 corrections](qbig-register-a2-corrections.md).
Legacy and managed citations are relative to `engines/radiance/` in the supplied project source snapshot;
`src/` citations refer to the supplied composed native tree without Git metadata. Exact digests are in
[source identity](register-v2-source-sha256.json); machine-local root resolution stays in the local report.
The earlier draft used legacy HEAD `fa2796fda` and reported `6bb26172` historically; those are not the
source identity of this independent pass. T1 A2/T2 labels below are historical author labels only.

Scope: 19 lane/row entries. The external sibling `lib/preservation-register-gemv-transport.md` owns GEMV
kernel variants/settings, tuning and transport mechanisms including rows 49–52. Its row references here
are external cross-references, not claims that the full sibling register has been published or approved.
The existing [F0/F1 page](README.md) separately owns identities and Runner consumers.

**What v2 changes against v1 (audit r11):**

- The opening "structural fact" (blanket "no native W4 GEMV row"; "every production W4 path is a BC-owned
  `lane_*` kernel") is replaced by the **constrained four-way account** (below). libhalo has an actual W4NL
  GEMV row behind `moe_gemm_w4a8i8` (INT8 activations, parts==1 (does not serve legacy fused GU parts=2;
  accepts token or sorted activation order, audit r13), gfx11 family, parent-launch gates), and native
  `moe_gemm_w4a8` already runs W4NL64 with E4M3 activations as a **grouped GEMM**
  (`moe_gemm_launch<2>`, src/libr4d/r4d_moe.hip:3235-3237, T1 A2). The true gap is **no equivalent
  decode-GEMV implementation found** for the W4H2 cell **in the supplied native source tree** (audit r13) —
  full characterization with file:line is gemv-transport register row 8.
- The pin paragraph: `r4d_moe_gemm_pin_long_rows` and the long-run split are **managed libr3 rewrite**
  functionality (components/libr3/native/r4d_moe.hip.rw:277-289, split gates :306-320, T1 A2), **absent from
  stock native libr4d** (grep of `src/` empty, T1 A2) — v1's "all three exist in libr4d" is wrong.
- W4-1/W4-2: current production geometry cited (moe_lane_gemm.h:683 OutputLane N128/K128/RB8; :840 Quad-DPP
  N32/RB16; separate GU/DN crossovers rad46_rows_policy.h:19-52, T1 A2); Quad8 = `kQuadV2GuRB` (gate/up only,
  :841-844) and RowLane remain **sweep variants**; "MISSING" → "no identified equivalent specialized
  implementation" (audit r11); the "slower fallback" speed claim is dropped (comparative speed on the no-WMMA
  cards is **not demonstrated**, audit r11); the WIN numbers carry the historical/not-independently-verified
  caveat.
- F-1/F-2: the native scatter rows fuse histogram + prefix + placement (and, in the inverse form, the inverse)
  in **one workgroup** (src/libr3d/r3d_moe_scatter.hip:1-6, T1 A2); the gap is the **entire
  mailbox-specific fused front end**, not launch separation per se; scatter and scatter-inverse are not
  necessarily sequential operations, and the output gather is not a prologue operation (audit r11); the
  native sort is a **functional analogue** of the F-2 count/prefix/scatter part.
- IO-2: native `moe_gather` sums expert **outputs** back to token outputs (src/libr3d/r3d_moe_gather.hip:1-5,
  T1 A2) — the **other end** of the chain from SPARSE_ACT's routed **input activation** copy, not a
  replacement for it; separate input-copy byte/latency evidence is required (gemv-transport row 14, audit r11).
- T-1: pin ownership split (stock native vs managed libr3 rewrite). T-2: "survives automatically" → automatic
  preservation **unproved** (audit r11 L T-2). R-2: the consumption point is now **located** —
  r3_moe_worker.cpp:604-608 (T1, gemv-transport row 28). GEMV-B: the blanket native-absence claim is replaced
  by the four-way reference.
- RUM19.md citations re-resolved to the current revision (preservation enumeration :34, first-eligible
  selection :65/:84, prequeued lanes :90, transport semantics/epoch :94, deletion/parity gate :98,
  explicitly-BLOCKED :100, RDNA2 cell :108; T1 A2).
- The capture restriction (`performance_admitted: false`, model `qwen3.8-next-flash-fp8-iq4r-moe` — the
  FP8/IQ4R checkpoint, not the W4 control) is propagated into the WIN and risk language (gemv-transport risk
  9): source comments establish that historical measurements were recorded; they do not supply independently
  checked raw measurements, route distributions, or present-day parity (audit r11).

## Method and source split

- **BC component source** (the legacy kernels being inventoried): `engines/radiance/components/moe-remote/*`
  — read directly; line numbers below are from this tree.
- **Native counterpart source**: the supplied composed Radiance tree `src/` (`libr3d`, `libr4d`, `libhalo`,
  `libavx`, `libref`). **Managed providers** (v1's note that "components/libr3 does not exist" is corrected):
  `components/libr2` (the gfx1030 provider) and `components/libr3` (the gfx1100 provider, whose `native/*.rw`
  composed rewrites carry the long-rows pin — T-1 below) **are** bigcherry components; the R3_MOE_NATIVE
  carrier is components/libr3/component.toml (gemv-transport row 21, T2).
- **ISA → library**: `libr3d` = gfx11 (the 7900 XTX pair), `libr4d` = gfx12 (R9700), `libavx` = CPU host,
  `libref` = reference, `libhalo` = gfx11 family including gfx1151 (Strix Halo); build eligibility is not current deployment.
- **Why this register exists** (RUM19.md:34, :98; T1 A2): native kernel selection is **first-eligible-library-wins**
  (priority is only *within* a library; a negative launch **aborts** with no automatic next-row fallback —
  RUM19.md:65,:84; `src/core/plugin/select.cpp:195-226` establishes first-eligible-library selection and
  `src/core/runtime/issue.cpp:1282,1295` launches once and aborts on a negative result — audit r13; the
  planning document's own `issue.cpp:1284` line is stale for the supplied code and is not independent
  verification). Therefore a legacy helper
  optimisation that *wins* survives the H5 executor deletion **only if** it is (a) ported as a
  narrowly-constrained row in a **managed provider**, or (b) retired with **evidence that native is as fast**,
  or (c) kept as genuine transport/runtime optimisation outside compute (RUM19.md:34). An optimisation with a
  native counterpart that is *slower* is the dangerous case: delete it and the native row silently takes over
  at the worse speed.

### Native baseline the helper binds today (anchor for the "counterpart" column)

`moe_remote_gpu.h:1468-1479` (`load_plugin`) binds, by (op, name):

| Helper role | Native row (op / name) | Binds at |
|---|---|---|
| W4 grouped GEMM (`moe_`, the W4 prefill fallback) | `moe_gemm_q` / **`moe_gemm_w4a8`** | moe_remote_gpu.h:1468 |
| FP8 grouped GEMM (`moe_fp8_`) | `moe_gemm_q` / **`moe_gemm_fp8a8`** | moe_remote_gpu.h:1473 |
| Plain activation quant (`quant_plain_`) | `quant_act_fp8` / `quant_act_fp8` | moe_remote_gpu.h:1474 |
| Gated quant, rotated (`gated_quant_`/`gated_had_`) | `gated_had_quant_fp8` / `gated_had_quant_fp8` | moe_remote_gpu.h:1470 |
| Gated quant, plain (`gated_plain_`) | `gated_quant_fp8` / `gated_quant_fp8` | moe_remote_gpu.h:1475 |
| Token gather (`gather_`) | `moe_gather` / **`moe_gather_bf16`** | moe_remote_gpu.h:1472 |
| Hadamard activation quant (`had_quant_`) | `had_quant_act_fp8` / `had_quant_act_fp8` | moe_remote_gpu.h:1469 |

Native **pin** symbols the helper `dlsyms` to tune the *native* grouped GEMM: `r4d_moe_gemm_pin_prefill`
(r4d.h:703, r4d_moe.hip:3219) and `r4d_moe_gemm_pin_down_tile` (r4d.h:712, r4d_moe.hip:3221) exist in **stock
native libr4d** (T1 A2). `r4d_moe_gemm_pin_long_rows` **does not**: it is introduced by the **managed libr3
rewrite** (components/libr3/native/r4d_moe.hip.rw:277-289 — hunk marker :277, pin variable :282, `extern "C"`
symbol :289), and the long-run split it gates (`!I8 && g_moe_long_rows > 0 && wide_n && !dn_wide &&` sufficient
scratch, :306-320 — "the long-run split is the 8-wave 128-column form only (the helper's)", :306) lives or dies
with that composed provider (T1 A2, re-read this session; grep of `src/` for the symbol is empty).

### The structural fact the register reduces to (v1's blanket claim corrected, audit r11)

In production the helper runs a **native** row for FP8 grouped GEMM (moe_remote_gpu.h:1006, :1134 — the
grouped-GEMM fallback of the non-`rowk` FP8 paths, audit r13) and native gated quant only when lane quant is disabled or ineligible (:1055-1079, native fallback :1074), and — on the WMMA
cards — for the **W4 grouped GEMM** (the `moe_` fallback binds
`moe_gemm_w4a8`, moe_remote_gpu.h:1468). The **BC-owned `lane_*` kernels** include W4 decode GEMV when `rowk` is false and the selected GU/DN GEMV
variants satisfy their eligibility and geometry checks; a request with ≤32 tokens is not sufficient to establish
W4H2 dispatch. On no-WMMA cards with `conf.rows` enabled, the accurate W4 rows take precedence for large lanes; architecture metadata alone does not prove live enablement. The
four-way native implementation inventory below describes operand/shape alternatives, not universal W4H2
selection.

1. **No managed native row serving the complete W4H2 cell was identified in the inspected managed-provider
   sources** (audit r13): w4nl64a8h weights — the **16-entry w4nl codebook**
   (moe_lane_gemm.h:32-33 `kGemvW4nl[16]`; the same table as `kW4nlTable`, src/libhalo/halo_args.h:279-281)
   with **E4M3 weight scales per 64 K** — with **E4M3 activations** (moe_lane_gemm.h:404-405), GU parts=2 +
   DN parts=1, ≤32 **request/token** rows, gfx1100 + gfx1201.
2. **Upstream native: no equivalent decode-GEMV implementation found** for that cell **in the supplied native
   source tree** (audit r13). Operand acceptance is **not** the gap: `moe_gemm_w4a8` already dispatches W4NL64 to `moe_gemm_launch<2>` with E4M3 activations as a
   grouped GEMM (src/libr4d/r4d_moe.hip:3235-3237, T1 A2; the non-I8 launcher requires RAD_F8E4M3 activations,
   :2895, T1 A2).
3. The **characterized functional alternatives** do not match the complete cell; their mismatches differ
   (libhalo: INT8 activations/parts==1/gfx11; libr4d one-token: BF16 K128 weight scales): (i) libhalo W4NL GEMV — row `moe_gemm_w4a8i8` (src/libhalo/halo_rows.cpp:10157-10169,
   T1 A2), W4NL64 weight plane but **INT8 activations**, parts==1 (does not serve legacy fused GU parts=2;
   accepts token or sorted activation order, audit r13), band `T <= 4*top_k` with
   `T` counting **routed output rows**, K ≤ 4096, group 128, gfx11-family build only, behind parent-launch gates
   (automatic form, down-decode pin zero, `ncls==2`, decode band, each N divisible by `64*parts` —
   src/libhalo/halo_moe_gemm_q.hip:1075, :1280, :1426, :1432-1433, T1 A2); (ii) libr4d one-token W4 row —
   `moe_w4_rows_kernel` behind `moe_gemm_w4a8` for dtype **w4a8h or w4nla8h** (both 16-level; w4nla8h is the
   same 16-entry w4nl codebook) with **BF16 weight scales per 128 K** (src/libr4d/r4d_moe.hip:3229-3230, T1 A2),
   band `T <= top_k && T <= 32` counting **routed output rows** (:3005, T1 A2), pin-gated (:3005-3006, T1 A2),
   **not down-only**: `mode` carries `parts` and the token/sorted a_order (:2996-2997, T1 A2), the kernel maps
   columns into parts (:1901-1905, T1 A2) and takes the token's activation row or the sorted row (:1910,
   T1 A2); the shared launcher checks parts > 0, N % (64*parts), group 128 and the activation dtype
   (:2876-2897, T1 A2).
4. **No identified equivalent specialized implementation** of the OutputLane/Quad-DPP/RowLane rows in the
   supplied native libraries (audit r11) — "no counterpart" means that, **not** an absence of functional W4 GEMM.

The **T-count distinction is load-bearing**: the native bands count **routed output rows**; the legacy 32-row
threshold counts **request/token rows** (audit r11). **Neither** alternative has any ≤32-band measurement
against W4H2 on the W4 checkpoint on either ISA, and neither establishes whole-chain W4H2 parity over the
legacy 1-32-token window (audit r11). The 1–32-token W4H2 cell is an operand/benchmark comparison domain, **not**
an unconditional dispatch band. Small-lane `rows` is class capacity; large-lane `rows` is request size; `rowk`
and independent GU/DN geometry determine actual execution (`moe_remote_gpu.h:867-894`, `worker_lanes.h:248,255`).

### W4 compute path by card class (resolves "which rows are *active*")

`R3_MOE_WORKER_ROWS` (component.toml:276, default 0) is *"Set for a card whose archs.yaml entry has `rows-kernel = true`
(no matrix instructions; RAD23)."* So:

- **Decode W4 (small lane), when `rowk` is false:** BC **W4 GEMV** can select `lane_moe_gemv_w4h2` only when W4H2 is enabled and its per-stage geometry is eligible (`moe_remote_gpu.h:51-93`, `gemv_geometry.h:205-242`); otherwise selection may use another eligible variant or checked grouped GEMM. Configuration:
  `R3_MOE_WORKER_GEMV_W4H2` (toml:125, default 1, **validated**). `rowk` takes precedence over GEMV
  selection: a large lane with `rows=true` can choose the accurate rows even at ≤32 request rows, and a
  small lane dispatches at its fixed class capacity, not the live request row count (GEMV-B; audit r13).
  (GEMV kernel internals = gemv-transport register row 8; boundary + counterpart stated here.)
- **Prefill W4 (large lane), no-WMMA cards (gfx1030 / 6900 XT):** BC **RAD46 accurate rows** (OutputLane/Quad16),
  `R3_MOE_WORKER_ROWS`. This is the RUM19:34 "accurate W4 outputlane/quaddpp/rowlane" production path (T1 A2).
  On gfx1030/no-WMMA cards **with `conf.rows` enabled**, large-lane W4 requests take the accurate
  OutputLane/Quad16 rows; `rows-kernel:true` metadata and an example fixture do not independently prove current
  settings or use on every deployed card. Per-card live configuration is UNKNOWN pending a resolved
  manifest/runtime trace.
- **Large-lane W4 on WMMA cards (gfx11/gfx12):** with `rowk` false, the configured row window can select an
  eligible decode GEMV separately for GU and DN; an eligible `moe_gemm_w4a8` grouped GEMM is the per-stage
  fallback when GEMV is disabled or ineligible (`moe_remote_gpu.h:867-894,996-1017,1125-1140`). Selection and
  full-chain parity must not be inferred from a row-count threshold alone.
- **FP8 (block-scaled), historical legacy execution:** `rowk` selects `lane_moe_rows_fp8` (no-WMMA, RAD06);
  otherwise the eligible FP8 GEMV variant can serve small lanes and permitted small large-lane requests
  (moe_remote_gpu.h:867-884,995-1006,1125-1134; FP8 preferences select the wide/H2/MR variants, :87-92),
  with native `moe_gemm_fp8a8` as grouped-GEMM fallback. These legacy consumers must be audited before
  retirement; this inventory does not admit retired block-FP8 weight serving in the native cutover (audit r13).

---

## Register table — LANE & ROW side (v2)

Status key for "wins": **WIN** = measured faster than its baseline, number cited — **caveat (audit r11): the
source-comment numbers are historical records; they are not independently checked raw measurements, route
distributions, or present-day parity, and the three W4-relevant captures are `performance_admitted:false` on the
FP8/IQ4R checkpoint (gemv-transport risk 9)**; **analogue** = a native operation with related functionality,
not evidence of identical arithmetic, scheduling, eligibility or full-chain results; **transport** =
memory/lifecycle, RUM19 says keep outside compute; **loser/shelved** = historical reported negative result;
**candidate** = not in production.

| # | Item (file:line) | What it does | Enablement (component.toml) | Measured evidence it WINS | Nearest native counterpart | Proposed action |
|---|---|---|---|---|---|---|
| W4-1 | **W4 rows, OutputLane** — `lane_moe_rows_w4_outputlane` moe_lane_gemm.h:685; geometry constants **moe_lane_gemm.h:683 `kOutputLaneN=128, kOutputLaneK=128, kOutputLaneRB=8` (T1 A2 this session)**; dispatch moe_remote_gpu.h:973-983 (gu), :1104-1113 (dn) | One thread owns one output column; weight rows LDS-transposed so lanes read adjacent columns; double-buffered act+weight tiles; group-fold dot8/dot16, no cross-lane reduce. The **small-row** accurate W4 form (no-WMMA cards) — the **Production policy** geometry, conditional on row-kernel enablement and valid geometry, at/below the GU/DN crossovers (rad46_rows_policy.h:19-52, T1 A2) | `R3_MOE_WORKER_ROWS` (toml:276, default 0; requires `conf.rows` for the large lane; archs metadata alone does not prove deployment); then `rad46_rows_form` Production → OutputLane when rows ≤ crossover (rad46_rows_policy.h:51-52, T1 A2) | **WIN (historical, source comment — not independently re-measured, audit r11)** — rad46_rows_policy.h:20-23 (6900 XT, req-18-*): at 64 rows outputlane beats quad (gu 862/880 vs 1874/1248; dn 550/372 vs 1001/633, tenths-µs); the crossover interpolation (rad46_rows_policy.h:24-27) yields **gu≈309 / dn≈922** — recomputed from the constants this session (T1 A2), not re-measured. status experimental. | **No identified equivalent specialized implementation found** in the supplied native libraries (audit r11/r13): the native `moe_gemm_w4a8` grouped GEMM exists — incl. W4NL64 with E4M3 activations (src/libr4d/r4d_moe.hip:3235-3237, T1 A2) — but its tile/arithmetic differ, and **comparative speed on the no-WMMA cards is not demonstrated** (audit r11). The managed gfx1030 provider builds r4d_moe through its compatibility tile; units.txt's omitted integer-WMMA units must not be conflated with all W4 E4M3 grouped-MoE code (components/libr2/CMakeLists.txt:24-29,43-61; audit r13). Actual eligible replacement selection, execution and parity for this cell are **UNKNOWN** | **KEEP / port or replace only after eligible per-card parity; replacement UNKNOWN** (audit r13): narrow native row override in a managed provider for `rows-kernel=true` cards, **or** retire with per-card evidence native `moe_gemm_w4a8` matches on those cards. **HIGHEST RISK.** |
| W4-2 | **W4 rows, Quad16 / Quad8 (quad-DPP)** — `lane_moe_rows_w4_quaddpp` moe_lane_gemm.h:850; geometry constants **moe_lane_gemm.h:840 `kQuadDppN=32, kQuadDppRB=16` (T1 A2 this session)**; `kQuadV2GuRB = RB/2` (gate/up only, :841-844, T1 A2) is the **Quad8 sweep variant**, never Production; dispatch :929-950 (gu), :1094-1103 (dn) | Four adjacent lanes own one output column; quad-lane-0's ordered `v_add_f32_dpp` fold; RAD49 register byte-permute W4 decode folded into the broadcast (moe_lane_gemm.h:845-848). The **large-row** accurate W4 form above the crossovers | `R3_MOE_WORKER_ROWS`; `rad46_rows_form` → Quad16 when rows > crossover (rad46_rows_policy.h:51-52, T1 A2; **separate GU/DN crossovers** :30-31, T1 A2) | **WIN (historical, source comment, audit r11; means per audit r13)** — rad46_rows_policy.h:21-23: at the 2048-row endpoint, the mean of the three recorded quad-minus-outputlane differences is −4896 GU and −467 DN tenths-µs; individual requests do not all favor quad. These source-comment observations establish the policy inputs, not general native parity. RAD49 (moe_lane_gemm.h:845-848): bit-identical to the RAD46 form on 40 captured tail requests, **9% less GEMM time** on gfx1030 (recorded claim; not independently reproduced). | **No identified equivalent specialized implementation found** in the supplied native libraries (same as W4-1; audit r11/r13) | **KEEP paired with W4-1** (port or retire only after eligible per-card parity; replacement **UNKNOWN**, audit r13): narrow native row override (paired with W4-1). **HIGHEST RISK.** |
| W4-3 | **W4 rows, RowLane16 / RowLane8** — `lane_moe_rows_w4_rowlane` moe_lane_gemm.h:1009; dispatch :951-972 (gu only) | Each 4-lane group computes ONE output for four independent routed rows; quad shuffles share packed weights; no DPP. | `R3_MOE_WORKER_ROWS` + **replay-sweep only** (`set_rad46_sweep_variant` moe_remote_gpu.h:216-229; Rad46Sweep::RowLane16/8; rad46_rows_policy.h:43-48, T1 A2). `rad46_rows_form` Production **never** returns RowLane. | **UNVERIFIED / candidate** — "Measured speed and bit identity must be checked with --replay-sweep before promotion; no normal worker request dispatches this candidate" (moe_lane_gemm.h:1006-1007). Not in the production path. | No identified equivalent specialized implementation found (audit r11/r13) | **KEEP as replay-sweep candidate; no production preservation target unless independently validated and promoted** (audit r13). |
| W4-4 | **W4 rows, StockReplay (historical, inaccurate)** — `lane_moe_rows_w4_stock_replay` moe_lane_rows_stock_replay.h:19; dispatch :984-993 (gu), :1114-1122 (dn), Rad46Sweep::Stock only | fp16-operand `v_dot2_f32_f16` rows, double-buffered; the RAD23 original. "Production W4 rows dispatch must never enter this file" (:2-3). | Replay-sweep Stock only (moe_remote_gpu.h:216-229) | Baseline the accurate forms beat — moe_lane_rows_stock_replay.h:11-15 (gfx1030 tail, rowsk.hip): Historical source-comment observations: original kernel GU 2563→1911 us and DN 1994→1568 us; double buffering GU 1924→1765 us and DN 1568→1406 us. These are separate comparisons, not one continuous GU series. No present-day performance parity is proved (audit r13). Not a production win (it *is* the pre-RAD46 baseline). | N/A (diagnostic) | **KEEP as a diagnostic replay-sweep baseline; exclude from production and from the production preservation target. Retire only after its sweep consumers are intentionally retired** (audit r13). |
| W4-5 | **Accurate-geometry fail-closed gate** — moe_remote_gpu.h:898-907 | W4 rows require complete K128 groups; "the historical inaccurate fp16-scaled path is absent from production"; unsupported tile geometry returns −EINVAL instead of restoring the precision regression. | Always (W4 rows path) | n/a (correctness gate, not a perf win) | n/a | **KEEP the fail-closed K128 geometry guard** in any rows port. This prevents the known inaccurate-geometry fallback; precision and whole-chain correctness remain **UNKNOWN** until independently tested. |
| GEMV-B | **GEMV-vs-rows/GEMM selection by row count** (boundary; kernel = gemv-transport register) — moe_remote_gpu.h:867-884 (audit r13): when `rowk` is false, GEMV is requested if `gemv_ && (lane_is_small(lane, lane_shape_.slots) || rows <= gemv_large_rows_)`; GU and DN eligibility are resolved independently before launch. `rowk = (rows_ && !lane_is_small(...)) || (settings().rows_small && lane_is_small(...) && rows <= 16)` takes precedence. Here `rows` is the fixed class capacity for a small lane and the request size for a large lane. W4H2 additionally requires its variant/geometry eligibility; a row-count threshold alone does not establish its selection. :896-907 W4 gate; :908-909 rad46 form; identity fixed pre-launch, no post-launch fallback :875-876; failures refuse at :884-894 | Chooses decode GEMV (small lane / ≤GEMV_LARGE_ROWS) vs BC rows (no-WMMA) vs native grouped GEMM (WMMA). Kernel identity + LDS + occupancy resolved before any output writer runs (gemv-transport rows 38/52). | `R3_MOE_WORKER_GEMV` (toml:105, default 1); `R3_MOE_WORKER_GEMV_LARGE_ROWS` (toml:269, default 0, **Flash-Next sets 32** per toml:129 — historical component default; the typed serving default is also 32, serving.cpp:120-121, audit r13); `R3_MOE_WORKER_ROWS` (toml:276) | **WIN (of the GEMV it selects; historical, non-admitted capture, audit r11)** — toml:129: W4H2+LARGE_ROWS=32 → XTX expert step **470→262 us**; toml:108: decode 69.7→95.5 tok/s (paired values from distinct experiments, audit r13). The boundary is what can route the ≤32-request-row window to the GEMV **when `rowk` is false** (audit r13). | The selection is BC (Runner); native selection is first-eligible-wins (no BC twin, RUM19.md:65,:84 T1 A2). The kernel it selects has the **four-way native account** (gemv-transport row 8) — v1's blanket "no native W4 GEMV row" is corrected there (audit r11) | Keep the selection **behavior** through a constrained shared provider selection (maps rows→{gemv,row,gemm}), not a duplicate private dispatch table; full equivalence **UNKNOWN** (audit r13). GEMV kernel = gemv-transport register. |
| Q-1 | **Lane quant stage** — `lane_gated_quant<ROT>` moe_lane_quant.h; dispatch moe_remote_gpu.h:1055-1079 (else native :1074) | Gated activation + E4M3 requantise between gate/up and down; **arithmetic counterpart** of native `gated_had_quant_fp8`/`gated_quant_fp8` (libr4d implementation `src/libr4d/r4d_fused_quant.hip:280-316,95-106`; gfx11 software E4M3 pack `lane_cvt_pk_fp8_f32`, managed reproduction `components/libr3/r3_compat.h:47-79`; upstream libr3d differs — see counterpart cell, audit r13) but **stops at q->route_count on device** (moe_lane_quant.h:81) instead of rows×top_k (kernels are queued before the request arrives). | `R3_MOE_WORKER_LANE_QUANT` (toml:168, default 1); gate :1055-1057 (`gated_quant_==gated_had_||gated_plain_ && mid_w()%4==0 && …`) | **UNKNOWN (arithmetic and scheduling equivalence; performance unmeasured).** The legacy prequeued lane kernel checks the device-time `q->route_count` before quantising a row (`moe_lane_quant.h:81`), avoiding work on unused capacity. This is a plausible scheduling advantage, not an independently measured WIN. Managed libr3's compatibility quant has a source-level arithmetic counterpart in libr4d; upstream libr3d has different arithmetic/shape constraints. No admitted cutover parity or latency delta is established. | **gated_quant_fp8 / gated_had_quant_fp8** (native rows, bound :1470,:1475). Managed libr3's compatibility version of libr4d gated quant is the source-level arithmetic counterpart for the currently bound ACT=SiLU, group128, y-absent forms; libr4d implementation: `src/libr4d/r4d_fused_quant.hip:280-316,95-106`. Upstream libr3d gated quant is a functional analogue, not a proven exact replacement: plain SiLU operation order differs (`r3d_quant_fp8.hip:469-472`), and rotated quant uses an unrounded product and a single n=128 group (`r3d_gated_had_quant_fp8.hip:69-89,118`). Exact replacement equivalence and whole-chain parity are **UNKNOWN** (audit r13; gemv-transport row 15). | KEEP the device-time route-count early exit until an eligible provider implementation demonstrates the same prequeued behavior. Native gated quant is the arithmetic analogue; exact arithmetic and scheduling equivalence are **UNKNOWN** for cutover. No measured latency delta is established here (audit r13). |
| F-1 | **fuseroute** — the fused kernel is **`lane_front_small`** (moe_lane_front.h:224-231, T1 A2 — v1's `lane_route_small` is the name kept only in the consumer comment moe_remote_gpu.h:733, audit r11 G17); dispatch :792-814 | Small (decode) lane's **whole front end in one block**: activation copy + table select + route count/prefix/scatter/inverse (replaces 4 memsets + 4 kernels, ~10 launches); deterministic sorted order; ≤8 rows×top_k (kFuseMaxRoutes=256). | `R3_MOE_WORKER_FUSEROUTE` (toml:208, default 1, **validated**, evidence `docs/evidence/RAD06/R3_MOE_WORKER_FUSEROUTE.run.json`); gate :734 (small && rows≤8 && routes≤256) | **WIN (launch count, decode critical path; historical — the run.json is `performance_admitted:false` on the FP8/IQ4R checkpoint, not W4-control evidence, gemv-transport risk 9, audit r11)** — toml:211 "fewer launches and gaps in the request the engine waits for"; No independently checked current throughput gain or exact-output oracle is supplied here; the component marks this change validated and describes the result as equal, but device equality and W4 cutover parity are UNKNOWN. | **The native routing rows fuse more than their launch count suggests** (audit r11): the supplied `r3d_moe_scatter.hip` does the whole small sort (T ≤ 1024 for the small form) in **one workgroup** — histogram in LDS, exclusive prefix over n_expert ≤ 512 counts, placement (src/libr3d/r3d_moe_scatter.hip:1-6, T1 A2) — and the `moe_scatter_inv` form adds the inverse permutation in the same pass; libr4d registers the combined `moe_scatter_inv_i32` (src/libr4d/r4d_rows.cpp:10441, T1) alongside `moe_scatter_i32` (:10431, T1). Scatter and scatter-inverse are **not necessarily sequential operations**, and the output `moe_gather` (src/libr3d/r3d_moe_gather.hip:1-5, T1 A2) sums expert **outputs** at the other end of the chain — **not** a prologue operation. What has **no demonstrated native equivalent is the entire mailbox-specific fused front end** — activation copy + table selection + route count/prefix/scatter/inverse in one block (moe_lane_front.h:226-328, T2) | KEEP the mailbox-specific fused transport front end until a shared native declaration/provider or retained transport implementation demonstrates the same preparation and publication contract. If registered as a fused compute operation, require a shared explicit declaration and eligible split fallback; a row name/replaces annotation alone is insufficient. Native whole-front-end parity is **UNKNOWN** (audit r13; gemv-transport row 17, §2.3). MEDIUM (latency win on the decode path the engine waits for). |
| F-2 | **route prologue (non-fused)** — `lane_route_count` moe_lane_front.h:147, `lane_route_prefix<N>` :177, `lane_route_scatter` :199, `lane_route_inverse` moe_lane_reduce.h:9 | The multi-kernel routing prologue (large lane, or fuseroute off). Parallel one-block prefix scan. | Always (non-fused path); superseded by F-1 on the small lane | moe_lane_front.h:174-175: Historical source comment records approximately 43 µs for the previous serial prefix (one thread walking all 512). The current prefix's latency and measured savings are **UNKNOWN** (audit r13). | Native moe_scatter/moe_scatter_inv are functional analogues of expert grouping and inverse placement; the non-fused legacy scatter uses an atomic cursor and does not guarantee stable within-expert order (`moe_lane_front.h:199-214`) (src/libr3d/r3d_moe_scatter.hip:1-6, T1 A2). The legacy non-fused path also consumes the mailbox route subset/runtime expert-slot map. Generation-checked weight-table selection (F-3) and sparse activation masking (IO-2) are separate retained front-end operations; replacing routing does not replace those operations (audit r13). The mailbox front-end form (generation-checked pointer tables, device row mask) is BC-specific | **Keep as transport** (mailbox routing obligations; native replacement exactness/performance **UNKNOWN**, audit r13). |
| F-3 | **lane_select_tables** — moe_lane_front.h:119 | Maps a generation's `DeviceLayerTables` (gu/dn code/scale × 2 parity) into the lane's pointer banks; generation-checked. | Always (non-fused); folded into F-1 when fused | n/a (transport/residency) | n/a (BC generation/residency tables) | **Keep as transport.** |
| IO-1 | **vecio (activation copy)** — `lane_prepare_activation_v` moe_lane_front.h:43 (scalar :8); dispatch moe_remote_gpu.h:778-784 (vecio) / :786-790 (scalar); result-write half `lane_reduce_tokens_v` moe_lane_reduce.h:92 | Activation copy engine→lane and result write lane→engine in **16-byte accesses** (vs 1 byte / 2 bytes a thread) over the mapped host memory. | `R3_MOE_WORKER_VECIO` (toml:175, default 1, **validated**, evidence `docs/evidence/RAD06/R3_MOE_WORKER_VECIO.run.json`); gate :755 | **WIN (memory access width / PCIe; historical — run.json `performance_admitted:false`, FP8/IQ4R checkpoint, gemv-transport risk 9, audit r11)** — toml:178 "bit-identical"; moe_lane_front.h:40-42: scalar 5 MB copy took **~0.35-0.8 ms** (the cost removed). The component and reduce source describe bit identity; no independent device equality or current throughput oracle is supplied. Exact output and W4 cutover parity remain **UNKNOWN**. | **Transport** — mapped-host↔device movement; native `moe_gather`/`moe_scatter` exist but this specific mapped-PCIe 16B copy is BC transport. | **Keep as transport** (genuine IO optimisation, outside compute). MEDIUM (validated; big on narrow links). |
| IO-2 | **sparse_act** — `lane_mark_rows` moe_lane_front.h:78, `lane_prepare_activation_sparse` :88; dispatch moe_remote_gpu.h:766-777 | With VECIO enabled and the non-fused large-lane path selected (`moe_remote_gpu.h:759-777`), copies **only the activation rows the routes name** (device-built row mask); a row no route names is never read. | `R3_MOE_WORKER_SPARSE_ACT` (toml:161, default 1); gate :758/:766 | **WIN (historical, source comment, audit r11)** — toml:164: the full-row activation read is **~1.5 ms of a 2048-row chunk** on PCIe 3.0 ×4 (**3.57 GB/s measured**), "nearly all of the RX 6900 XT's fixed per-request floor." | **Transport** — no native input-copy counterpart identified (audit r11): SPARSE_ACT copies the routed **input activation** rows from mapped host memory into device staging (moe_lane_front.h:88, T1 A2); the native `moe_gather` rows sum expert **outputs** back to token outputs (src/libr3d/r3d_moe_gather.hip:1-5, T1 A2) — the **other end** of the chain, necessary for the native chain but **not a replacement** for the sparse input traffic (gemv-transport row 14) | **Keep as transport** until (a) the F2s gather/view-bounds fix lands (RUM19.md:22, T1 A2) **and** (b) separate input-copy byte/latency evidence shows the native chain does not re-introduce the full-row read (audit r11). MEDIUM-HIGH (removes a large per-request floor on PCIe-×4 cards). |
| IO-3 | **reduce (chunked token reduce + vecio write)** — `lane_reduce_tokens` moe_lane_reduce.h:46, `_v` :92, `lane_chunk_publish` :28-41; dispatch moe_remote_gpu.h:1163-1174 | One row/token, router-weighted f32 sum of this helper's experts (slot order, one bf16 narrow); writes mapped host result; drains stores before publish (gfx11 `s_waitcnt_vscnt` / gfx12 `s_wait_storecnt`). | Always; `_v` selected by VECIO; chunked publish when COMBINE on (C-1) | moe_lane_reduce.h:89-91: scalar 2-byte stores "ran at **~12 GB/s**" (the cost `_v` removes; historical, audit r11). Arithmetic "moe_gather over the slots this helper owns" (:43-44). | **moe_gather / moe_gather_bf16** (native, bound :1472). Native gather is the arithmetic analogue for the mapped routed slots, BF16 weights and absent shared arm (summed in ascending slot order, one block per token, src/libr3d/r3d_moe_gather.hip:1-10, T1 A2) — an arithmetic analogue, **not** identical write semantics: legacy route-less tokens are intentionally unwritten, whereas native gather writes zero. Keep mapped IO, store drains, chunk publication and the route-masked read contract. RUM19:116 records an M129 failure and a suspected gather band-height overrun; root cause and fix are not proved by that note (gemv-transport risk 4; audit r13) | Arithmetic analogue (write semantics differ, above); mapped-IO + drain = **transport**; full transport equivalence **UNKNOWN** (audit r13). LOW. |
| C-1 | **COMBINE (chunked large-lane reduce + helper-0 CPU pool)** — `lane_chunk_publish` moe_lane_reduce.h:28-41, `LaneChunks` :19-23; moe_remote_gpu.h:1154-1162 (chunk counters); worker_lanes.h:225-234 (`combine_step` while GPUs write), :42-51 (`Combine` struct, persistent futex pool) | Helper 0 combines the helpers' rows **chunk by chunk** (`kCombineChunkRows`) while its own GPU and the others' still write; `MIN_ROWS` threshold; `COMBINE_THREADS` persistent sleeping CPU pool. | `R3_MOE_WORKER_COMBINE_MIN_ROWS` (toml:183, default 256), `R3_MOE_WORKER_COMBINE_THREADS` (toml:189, default 8) — the two listed tuning settings do **not** turn combine on. Enabled only with `cfg.combine`, helper count 2..kCombineMaskBits and AVX2/F16C CPU support (`r3_moe_worker.cpp:585-598`); gated by cfg (worker_lanes.h:226; audit r13) | toml:182-193 (RAD18): win is overlapping the combine with in-flight GPU writes (historical, audit r11). No us number in toml; no `evidence=` (experimental) → **UNVERIFIED** (mechanism win). | **Transport/CPU-side** — **no identical native handoff counterpart found in the code inspected** (audit r11); the native engine is a single-process graph. The pool combines the routed helpers' BF16 rows into an FP16 output plane; `combine_row_f16` can mark a row with kCombineFallback so the engine reads the original helper planes instead (`worker_combine.h:3-9,99-105`) — a material contract, not just "CPU-side" glue (audit r13). | KEEP transport overlap, participant/identity checks, output encoding and fallback behavior together; exact replacement equivalence is **UNKNOWN** (audit r13). Hand-off glue; not a compute row being deleted. LOW for H5. |
| R-1 | **power save / park** — worker_lanes.h:27-39 `wait_burst`, :301-304 (power_save branch), :320-341 `park_lane`; moe_lane_reduce.h:159-169 `lane_publish_done` (publish_limit; the per-request epoch/slot stores were **removed** — a trace stamp + one release store remain, T1 A2, gemv-transport row 42); moe_remote_gpu.h:1298 `set_publish_limit` | Between bursts, small lanes release + drain their pre-queued waits and park; the helper GPU idles instead of holding a pending wait that keeps a gfx11 MEC busy. | `R3_MOE_WORKER_POWER_SAVE` (toml:230, default 1) | **WIN (power; historical, audit r11)** — toml:233: idle **~10 W vs ~95 W** on an XTX; `0` keeps waits armed for **~0.3% faster decode dispatch at +85 W**. | n/a (BC lane lifecycle over the mailbox) | **Keep as transport/lifecycle.** LOW. |
| R-2 | **queue warm** — config toml:237; consumption point **located** (audit r11 L R-2): r3_moe_worker.cpp:604-608 (T1, gemv-transport row 28 — `QueueWarm warm; if (!warm.start(h, cfg.power_save && cfg.queue_warm))`, started after the lane streams exist so it counts their queues; declared before the lanes so it destroys after the stop) | (intended) activate idle placeholder queues during a burst to oversubscribe compute slots. | `R3_MOE_WORKER_QUEUE_WARM` (toml:237, default "", **SHELVED**, evaluated) | **loser/shelved** — toml:240: Flash-Next layout, switching placeholders mid-burst → **CPF page fault on both XTX**, MES REMOVE_QUEUE failed, **both GPUs mode-1 reset**; standalone harness did not show it. (A defect, not a win.) | n/a | **RECOMMEND RETIRE / do not preserve as a production optimisation; keep disabled.** QueueWarm remains wired into the helper but is default-off and historically shelved after the recorded two-XTX fault/reset. Confirm all remaining consumers and remove them deliberately if cleanup is approved; no live-production win or safe re-enablement is proved. |
| R-3 | **pre-queued small lanes / small classes** — worker_lanes.h:245-310 `run_small` (pre-queues kQueueDepth=4 at fixed class rows), :248 (class rows); moe_remote_gpu.h:579-630 `prepare_lanes` (the allocation behaviour behind it — buffers only for open lanes of enabled classes, prepared once, verified against the shared footprint — is **gemv-transport row 50**, T1 A2) | Up to 4 ascending pre-queued small-lane sizes (e.g. 4,8,16,24); a step takes the first lane that fits else the large lane; avoids padding a 24-row lane for a 4-row step (~25% cost). | `R3_MOE_WORKER_SMALL_LANES` (toml:295, default "", experimental), `R3_MOE_WORKER_SMALL_ROWS` (toml:289, default 64) | toml:298: mechanism win (avoids padding cost + large-lane bounce; historical, audit r11). No headline tps in toml; no `evidence=` → **UNVERIFIED**. | n/a (BC lane lifecycle; RUM19.md:90 "preserve prequeued lanes and memory residency", T1 A2) | **Keep as transport/lifecycle.** LOW. |
| T-1 | **native-row pins: moe_form / down_tile / long_rows** — moe_remote_gpu.h:1481-1510 | Pin the **native** grouped GEMM form (16-row decode / 32-row prefill), the down-projection tile (64/128-col vs 256-col 16-wave, body at src/libr4d/r4d_moe.hip:3095-3141, T1 A2 — gemv-transport row 12), and the long-run MT=4 slice. **Ownership split (audit r11):** `r4d_moe_gemm_pin_prefill` (r4d.h:703, r4d_moe.hip:3219) and `r4d_moe_gemm_pin_down_tile` (r4d.h:712, r4d_moe.hip:3221) are **stock native libr4d** (T1 A2); `r4d_moe_gemm_pin_long_rows` is **managed libr3 rewrite** — components/libr3/native/r4d_moe.hip.rw:277-289 (hunk :277, variable :282, symbol :289), split gates :306-320 (`!I8 && g_moe_long_rows>0 && wide_n && !dn_wide &&` sufficient scratch, :308) — **absent from stock native libr4d** (grep of `src/` empty, T1 A2). | `R3_MOE_WORKER_MOE_FORM` (toml:140, default 0), `R3_MOE_WORKER_MOE_DOWN_TILE` (toml:147, default ""), `R3_MOE_WORKER_MOE_LONG_ROWS` (toml:154, evaluated) | These tune the **native** `moe_gemm_w4a8`/`fp8a8` row (RAD06 gfx1100 sweep; historical, audit r11). Tuning numbers = gemv-transport register settings side. | The stock-native pin symbols themselves (T1 A2); the long-rows form line is the **composed libr3 provider's**, not upstream's (audit r11). The unit of preservation is the helper's **applied** pin values (moe_remote_gpu.h:1481-1510), not the symbol names; automatic survival of the application is **UNKNOWN** (audit r13) | KEEP configured prefill/down-tile behavior until provider admission proves the same values are applied under the same eligibility conditions. The stock pin APIs exist, but automatic preservation of the helper's pin application is **UNKNOWN** — the typed default `handoff.moe_down_tile=true` (serving.cpp:123-124) is applied unconditionally at moe_remote_gpu.h:1497 and changes selection, so removing the Runner without transferring that call can lose the tuned value even though the symbol remains. KEEP the managed libr3 long-rows rewrite when enabled, or retire only with correctness and whole-chain parity evidence. Recorded bit identity is a claim to validate with an independent exact-equality oracle, not a proof of safe port (audit r13). Attribute detail to the gemv-transport register (rows 11-13). LOW. |
| T-2 | **ahalf / native / fp16 plugin config** — worker_plugin_config.h:18 (`BcR4dHelperConfig{s.native, s.fp16, s.ahalf, …}` → `bc_r4d_configure_helper`) | BC **patch configuration supplies native/fp16/ahalf to the managed provider**. In the managed libr3 W4NL64 non-I8 path, native mode is gated by `!I8 && W4==2 && settings.native`; fp16 selects the half forms and ahalf selects half activation staging (`native/r4d_moe.hip.rw:156-161,265`); engine twin `moe_ahalf`/`R3_MOE_AHALF`. Not a BC kernel. This is managed-provider behavior, not a stock-native capability inferred from the row name (audit r13). | `helperCommon/kernels/ahalf` (env `R3_MOE_WORKER_AHALF`; schema: `$defs/helperCommon/kernels/ahalf` = "Use half-precision activations"; engine `/spec/processes/engine/kernels/moe_ahalf`) | Configures the native row's activation staging; no separate BC measurement (it *is* the native kernel). No separately admitted performance gain is established; exact staging and cutover parity remain **UNKNOWN**. | **Native `moe_gemm_w4a8`** (this configures it); the schema prose is a label, not proof of staging across all native rows (audit r13) | The typed leaves are BC patch-provided (`bc_helper_config.h`, in `[coupling] patch-provided-files` toml:328). **Preservation through cutover is UNKNOWN until verified at admission** (audit r11 L T-2; audit r13) — KEEP admitted managed behavior. LOW. |

---

## Highest preservation risks (historical observations; replacement parity UNKNOWN — v2)

Ordered qualitatively by the size of historical source-comment observations and the apparent risk of losing each
mechanism at H5; neither present-day performance gain nor a numeric likelihood is established here. These are the
mechanisms RUM19.md:34 requires accounting for; first-eligible-library-wins native selection
(RUM19.md:65,:84, T1 A2) alone does not establish preservation:

1. **W4-1 + W4-2 — the RAD46 accurate W4 rows (OutputLane + Quad16).** `moe_lane_gemm.h:683/:685` and
   `:840/:850`, dispatched at moe_remote_gpu.h:918-1124, geometry switch rad46_rows_policy.h:51-52 (T1 A2).
   **WIN (historical, source comment — not independently re-measured, audit r11; endpoint means per audit r13)**:
   the 6900-XT crossover constants and RAD49's 9% (recorded claim). **No identified equivalent specialized
   implementation found** in the supplied native libraries (audit r11/r13) — but note the native
   `moe_gemm_w4a8` grouped GEMM **does** accept W4NL64 with E4M3 activations (src/libr4d/r4d_moe.hip:3235-3237,
   T1 A2); **comparative speed on the no-WMMA cards is not demonstrated** (audit r11). The managed gfx1030
   provider builds r4d_moe through its compatibility tile; units.txt's omitted integer-WMMA units must not be
   conflated with all W4 E4M3 grouped-MoE code (audit r13). These are the production W4 prefill compute on
   no-WMMA (`rows-kernel=true`) cards **with `conf.rows` enabled**; `rows-kernel:true` metadata and an example
   fixture do not independently prove current settings or use on every deployed card. Per-card live configuration
   is UNKNOWN pending a resolved manifest/runtime trace. If the executor is deleted and these are not ported as constrained
   rows in a managed provider, for gfx1030 the eligibility and successful execution of a native W4 replacement
   are **UNKNOWN**. Preserve the accurate rows until an eligible replacement demonstrates correctness and
   per-card whole-chain parity; do not assume a working grouped-GEMM fallback from the existence of a row in
   another ISA library (audit r13). v1's "the slower GEMM the BC rows were built to beat" is dropped as an
   unproved comparative claim (audit r11).
   **This is the single biggest preservation gap on the row side.** Action: KEEP/port OutputLane + Quad16 (and
   the fail-closed K128 gate W4-5) as narrowly-constrained rows in the provider, or retire only after eligible
   per-card parity is demonstrated; replacement **UNKNOWN** (audit r13).

2. **GEMV-B / W4 decode GEMV boundary (kernel = gemv-transport register).** The ≤32-request-row W4 window
   (Flash-Next `GEMV_LARGE_ROWS=32`) **can** route to `lane_moe_gemv_w4h2` when `rowk` is false; `rowk` takes
   precedence over GEMV selection and W4H2 additionally requires its variant/geometry eligibility — a
   row-count threshold alone does not establish its selection (GEMV-B; audit r13). **WIN (historical,
   non-admitted capture, gemv-transport risk 9, audit r11)** toml:129 (XTX expert step 470→262 us). The
   four-way native account (gemv-transport row 8, T1 A2): no managed row identified in the inspected
   managed-provider sources; **no equivalent decode-GEMV implementation found** upstream for the w4nl64a8h +
   E4M3-activation cell in the supplied native source tree (operand acceptance is **not** the gap —
   `moe_gemm_launch<2>` runs it as a grouped GEMM, :3235-3237); the two characterized alternatives (libhalo
   W4NL GEMV — INT8 activations, parts==1 (does not serve legacy fused GU parts=2; accepts token or sorted
   activation order), gfx11-only, parent-launch gates; libr4d one-token row — w4a8h/w4nla8h, BF16/128-K
   scales, band in **routed output rows**, pin-gated, not down-only) do not match the complete cell: libhalo differs in activation dtype/parts/ISA scope;
   the libr4d one-token form differs in its weight-scale plane. Neither has a ≤32-band measurement against W4H2 on the W4 checkpoint (audit r11).
   Flagging here because it is the headline W4 decode win and the boundary (this register) decides it; kernel
   internals are the gemv-transport register's.

3. **IO-2 — sparse activation copy** (`moe_lane_front.h:78/:88`, `R3_MOE_WORKER_SPARSE_ACT` default on).
   **WIN (historical, audit r11)** toml:164 (removes ~1.5 ms of the per-request floor on PCIe-×4 / 6900 XT).
   **No native input-copy counterpart identified in the supplied code inspected** (audit r11) — and the native `moe_gather` is **not** the
   replacement: it sums expert **outputs** back to token outputs (src/libr3d/r3d_moe_gather.hip:1-5, T1 A2),
   the other end of the chain; **separate input-copy byte and latency evidence** is required (gemv-transport
   row 14/risk 4). It is **transport** (mapped-host IO through a route mask), so per RUM19.md:34 (T1 A2) it is
   preserved *outside compute*; the risk is that it is not accidentally deleted as "kernel" and that the native
   path does not re-introduce the full-row read.

4. **F-1 — fused route prologue** (`lane_front_small`, moe_lane_front.h:224-231, T1 A2;
   `R3_MOE_WORKER_FUSEROUTE` default on, validated). **WIN (historical, non-admitted capture, audit r11)** =
   launch-count/latency on the decode path the engine waits for. The native comparison is the **narrower gap**
   (audit r11): native scatter already fuses histogram + prefix + placement (+ inverse, same pass) in one
   workgroup (src/libr3d/r3d_moe_scatter.hip:1-6, T1 A2) — what lacks a demonstrated native equivalent is the
   **entire mailbox-specific fused front end** (activation copy + table selection + routing in one block,
   moe_lane_front.h:226-328, T2). Transport, but on the decode critical path — confirm it survives as
   transport and that the native chain's routing ops don't add the ~10 launches it collapses (gemv-transport
   row 17/§2.3).

> Note on the **captures**: the three W4-relevant captures (RAD23 W4H2, RAD06 VECIO, RAD06 FUSEROUTE) are all
> `performance_admitted: false` and all ran on `qwen3.8-next-flash-fp8-iq4r-moe` (the FP8/IQ4R checkpoint, not
> the W4 control) — gemv-transport risk 9, T1. No number from them is W4-checkpoint performance evidence;
> source comments elsewhere establish that historical measurements were recorded, not independently checked
> raw measurements or present-day parity (audit r11).

## UNVERIFIED / open items (v2)

- **W4-3 RowLane**: candidate only (replay-sweep); confirm it stays out of production (no code change needed).
- **Q-1 lane-quant measured delta** and **C-1 combine delta**: plausible mechanisms, performance **UNKNOWN**, no us number in component.toml,
  no `evidence=` field — the concrete numbers, if claimed, must come from the RAD23/RAD18 planning items or a
  lease run (not inferred here).
- **R-3 small-lanes / R-1 power-save**: lifecycle wins, no headline tps in component.toml (historical numbers
  carry the audit r11 caveat).
- **FP8 rows kernel `lane_moe_rows_fp8`** (moe_lane_gemm.h:571, RAD06/14, `R3_MOE_WORKER_ROWS` on no-WMMA FP8
  cards): included under the W4 rows dispatch but its FP8 evidence is the RAD06 "shelved on gfx1100 −38%
  prefill" (toml:279); on a no-WMMA FP8 card it is the prefill path. Confirm per-card default of
  `R3_MOE_WORKER_ROWS` for the FP8 case (UNVERIFIED — toml:279 wording is about gfx1100, which is a WMMA card
  that uses native `moe_gemm_fp8a8` instead).
- **PR #2119** (the W4 prefill rows' host contract for gfx1030, w4-prefill design Slice 1, host-only): **status
  and device completion UNV** — not established by the code reads in this or the draft session; kept explicitly
  unverified until tied to inspected artifacts (audit r11).
- (v1's "R-2 queue-warm consumption point not located" is **resolved** — r3_moe_worker.cpp:604-608, T1,
  gemv-transport row 28.)

## Dedup boundary with the gemv-transport register (v2)

- **GEMV kernel variants** (`lane_moe_gemv`, `_wide`, `_h2`, `_w4h2`, `_mr`; `gemv_geometry.h` selection): the
  gemv-transport register (completed by claude27b-big against code). This register covers only the
  **row-count boundary** that selects them (GEMV-B) and the **four-way native account** (gemv-transport row 8)
  — v1's blanket "no native W4 GEMV" fact is corrected there.
- **Native-row tuning numbers** (T-1 pins, T-2 ahalf, `GEMV_H2`/`GEMV_WIDE` measured us): the gemv-transport
  register. They are **native config**, not BC kernels; the stock-native vs managed-libr3 ownership split for
  the long-rows pin is row T-1 here.
- **Transport mechanics** (pre-launch two-stage GEMV resolution, no-clear slot, chunked publish, completion
  stores, the full-width residency / per-lane buffers / scratch sizing / private-stream upload mechanisms):
  gemv-transport rows 38-42 and 49-52.
