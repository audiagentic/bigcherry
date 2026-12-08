# RCS29 collectives: the ten host-mailbox collective rows move into libr3d-bc

Rows (libr4d derives each `_host` row from its peer-to-peer row at load, `host_twins()` in `r4d_rows.cpp`; this host has no peer-to-peer link, so these are the collective rows every served multi-card layout selects):
`ar_gather_2rank_host`, `ar_oneshot_2rank_exact_host`, `ar_oneshot_2rank_wht6_host`, `ar_oneshot_2rank_wht6_lane_host`, `ar_rmsnorm_had_quant_iq8r_host`, `ar_hc_write_host`, `ar_gather_hc_write_host`,
and the three-rank `ar_gather_3rank_host`, `ar_oneshot_3rank_exact_host`, `ar_twoshot_3rank_exact_host`: the graph of `qwen27b-tp3-q8` (three ranks, taken with the installed release, `debug` graph over `/graph`) selects exactly these three, so the earlier `collective-unreached` classification (taken from two-card graphs) was wrong for them.
(libr3d-bc names: the same with `_bc`). The 62 collective rows of other wire forms and rank counts are dropped only provisionally (`collective-unreached`) until every shipped config's graph has been checked (S13).

## Class A: device assembly identical

Per kernel symbol (`tools/lab/radiance/unit_asm_compare.py`, libr3's build of the unit against this plugin's build, gfx1100), the eight units:

| unit | result |
|---|---|
| `r4d_ar_entry` | identical (whole unit) |
| `r4d_ar_gather_2rank` | 1 of 1 kernel symbols identical |
| `r4d_ar_oneshot_2rank_exact` | 28 of 28 identical |
| `r4d_ar_oneshot_2rank_wht6` | identical (whole unit) |
| `r4d_ar_ln_had_quant_i8` | identical (whole unit) |
| `r4d_ar_oneshot_Nrank_exact` (its three-rank row is moved; the 4- and 8-rank rows stay unregistered) | identical (whole unit) |
| `r4d_ar_gather_Nrank` | 3 of 3 kernel symbols identical |
| `r4d_ar_twoshot_Nrank_exact` | 31 of 31 identical |
| `r4d_fused_quant` (after its store-counter block became the shared rule) | 286 of 286 `quant` symbols and 42 of 42 `gate` symbols identical |

The two units that differ at whole-unit level differ only in the section directives of the functions (this plugin compiles with `-ffunction-sections`) and in the trailing `gpr_maximums` metadata, not in any kernel body.
Two things made the compare possible: the `s_wait_storecnt` -> `s_waitcnt_vscnt` rule that libr3 carries (one textual rule in this plugin's `rewrites.txt`, replacing the one-line block of the fused quantiser unit that held the same rule), and `BC_LIBR3_NATIVE`, which libr3 defines target-wide and the rendezvous code reads (`bc_engine_settings.h`). `unit_asm_compare.py`'s per-symbol reader accepted only `.globl` lines with a trailing comment; it now also accepts the plain form (a pattern that matched nothing was reported, not hidden).

## What is pinned

`tools/tests/release/test_collective_rows_in_libr3d_bc.py`: the owned table against libr4d's derived twins field by field (mutation-checked for each field class), the derivation rule's own text in the pinned source, the init map, both tunable tables (`tAr`, `tArLane`), concurrent / chain / collective answers (also in the built plugin), the unit list, the rewrite rule, and the single-form `s_wait_storecnt` guard over every file the units compile (the CMake unit list plus their includes). The two derivation functions (`host_twins()`, `host_init_for()`) are pinned whole, by token digest. The owned `r4d_cfg_ar` and `ts_*` readers are compiled for the host and compared with libr3's built ones (defaults, supplied keys, the four-rank fence at 131072 elements). The libr3 reference compare lists no deviation for any of the ten rows (libr3 selection, constraints, priority, chain, concurrent and collective answers equal).

## Not covered by this slice

The served check (a tp2 Qwen4 start through the plugin, then the S13 rehearsals of the 27B and Flash-Next layouts) runs with the S13 candidate build. The 4- and 8-rank rows are not moved: the S13 audit of every shipped config decides whether any selects them.
