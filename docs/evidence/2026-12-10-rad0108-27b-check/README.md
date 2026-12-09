# rad0108: the 27B check (2026-12-10)

Question from the owner via the lead: the 27B must be maintained or improved. rad0107 (in 2070.4.0) slowed one gdn row in the kbench
replay; does rad0108 (main) restore it, and does 27B decode move?

## Row geometry

The 27B config (`<models-root>/qwen3.8-27b/...`) has `linear_num_key_heads` 16, `linear_num_value_heads` 48, key and value head dim 128; Qwen4
has 32 value heads. The kbench fixture row that rad0107 slowed (k128 v128, 48 value heads, anchor state) is therefore the 27B's own gdn row.
`bc_plugin_ab.py` (docs/evidence/2026-12-10-kab08-bc-plugin-ab): rad0107 candidate / pre-rad0107 reference 1.14, 1.18, 1.26, 1.11, 1.04 at q_len 1, 2, 4, 8, 16
(repeat 1.25, 1.17, 1.26, 1.11, 1.07); rad0108 1.05, 1.04, 0.99, 0.94, 1.01; output identical (verdict ok, equal rel_l2 on every case), control op 0.98 to 1.03.

## Decode, qwen27b-tp3-long-q8 (two 7900 XTX + R9700, 7 drafts), two launches per arm, interleaved both ways

Arms: the installed 2070.4.0 release (rad0107) run from a scratch copy, and the lane build of main with rad0108 (spill sum 892, VGPR sum 59,680 in the plugin).
`bigcherry workload measure`, `gpu` lease per launch, stock power profile, production was down.

| Workload | 2070.4.0 (rad0107) | main (rad0108) |
|---|---|---|
| decode-1stream engine tok/s | 202.1, 200.2 | 200.0, 201.6 |
| decode-6stream aggregate tok/s | 304.5, 303.3 | 306.3, 306.0 |

1-stream: means 201.2 against 200.8, inside the spread of each arm; it sits in the 2070.3.1 range (202.4 / 200.7). 6-stream: +0.8 %, the two arms do not overlap but the
difference is below what these four launches can separate from the order effect. No regression against 2070.3.1 or 2070.4.0.
Whether rad0107 itself cost the 27B anything cannot be resolved at this resolution: the per-call loss on the row (about 1.5 to 3 us at q_len 1 to 4, 48 layers) is under one percent of a step.
(The 6-stream figure here is the workload's aggregate decode rate; the 2.7.0 bump evidence reported the engine aggregate, a different number.)
