# KAB08: the gfx1100 plugin A/B through libr3d-bc and kbench (proof run)

Tool: `tools/lab/radiance/bc_plugin_ab.py` (build, measure, run). The libr3 machinery of `unit_harness.py` (libr3 build, `--libr3`,
`r3_groups`, `plan`, Ninja dependency scoping) is deleted; `unit_harness.py` is gfx1201-only again.

Run: the production composition (main with rad0107) built as the whole libr3d-bc plugin through the component's own CMake (690 s,
cold) against a lane build from before rad0107 (`<work-root>/builds/<source-slice>/<plan>`: rad-kbench, shipped
libr3d-bc.so, fixture kernels.rkb). Card: one 7900 XTX under the `gpu` lease, two short runs.

Resource records (no card): 3,228 kernels compared; 3,104 unchanged, 124 changed, none added or removed. All 124 are
`r4d_gdn_recurrent_update_kernel` variants, the one unit rad0107 edits, so the harness build reproduces the lane's plugin
exactly where the source is the same (the A/A control is built in). Over the 248 variants: vector spills 1256 -> 892, VGPRs 59,712 -> 59,836,
SGPRs 16,462 -> 16,590.

Replay (rad-kbench through `kbench_ab.py`, plus a correctness run of rad-kbench per side):

| op | cases | output | timing, candidate / reference |
|---|---|---|---|
| gdn_chunk_scan (unchanged control) | 30 | identical (verdict ok, rel_l2 equal on every case) | 0.995 .. 1.037 |
| gdn_recurrent_update | 15 | identical (verdict ok, rel_l2 equal on every case) | see below |

Finding (not what the tool was built to find): in the fixture's geometry (k128 v128, 48 value heads, anchor state, the
`_bc` row), the candidate is slower than the reference at q_len 1, 2, 4, 8, 16: 1.14, 1.18, 1.26, 1.11, 1.04 in the first run;
1.25, 1.17, 1.26, 1.11, 1.07 in a second run with an A/A repeat (noise 2-8 %; only q_len 16 is indistinguishable there). The
5 cases of the other kernel family of the same op are flat (0.995 .. 1.04).
The Qwen4 decode result of RUM48 (gdn row 30.1 -> 27.7 us) is for variants that spilled; rad0107 trades VGPRs for fewer spills and the 48-head anchor row
does not spill, so there it only adds cost. Per call that is about 1.5 to 3 us at q_len 1 to 4; a 48-layer model pays that once per layer per step.
Not measured here: whether the 27B decode step moves (about 0.1 ms of a pass), and the Qwen4 geometry in kbench (the fixture has no such case).

Limits of the tool: kbench replays the recorded fixture only, so an op or geometry with no recorded case is reported unproven, never passed;
identity means verdict ok on both sides and equal rel_l2 (the correctness run, since `kbench_ab.py run` is timing-only).
