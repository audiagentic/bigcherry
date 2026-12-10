# Qwen4 whole-helper rate: the 200.229 vs 190 gap, one prompt, three seeds (2026-12-11)

**Correction (same day).** An earlier version of this page, and its commit title, said the gap is mostly the heat seed. That
is withdrawn. A third, derived heat ([derived-heat.md](derived-heat.md)) gave 208 steps and 48% acceptance, like hot-first,
but a step cost of 13.34 ms, within 1.1% of the screen's 13.20. So steps and acceptance do not track a heat's quality: each owner map
changes the numerics, the greedy text for this one prompt diverges, and acceptance moves 48-55%. The 200.229 screen was one
favourable single-prompt trajectory (193 steps), not a rate the engine loses. The remaining step-cost difference to the
screen is owner-map dependent, not an engine difference. Rates are compared on ms/step over several prompts, never on one
prompt's tok/s. The numbers below are kept unchanged; the findings under them are superseded by this paragraph.

Workload: the one of the 2026-12-08 screen: `stream_bench --no-calibrate --prompt-tokens 256 --max-tokens 512 --seed 7`
(459 prompt tokens, 512 output), one stream, DFlash2 depth 3, expert split 128,128, helper budget 1024 MiB, small rows 16,
prequeue auto, prefix cache on, `max-model-len` 65536 (the screen used 8192), stock power profile, `powersave` governor.
Current lane build, same build for both arms, three requests per arm on one launch (the three agree to 0.1%).
`summary.json` holds every request.

| Arm | engine tok/s | decode steps | tokens/step | acceptance | ms/step |
|---|---:|---:|---:|---:|---:|
| rum38 hot-first seed (the managed baseline seed) | 164.9 | 209 | 2.440 | 48.0% | 14.79 |
| measured heat (a live histogram of this model, rhp26) | 191.1 | 194 | 2.629 | 54.3% | 13.75 |
| 2026-12-08 screen (historical) | 200.2 | 193 | 2.6425 | 54.75% | 13.20 |

Findings as first written (superseded by the correction above):
- Steps and acceptance follow the owner map: the output text differs between maps (sha256 differs, and neither
  matches the screen's). A measured heat lands within one step of the historical count (194 vs 193); the hot-first seed needs 209.
  Hot-first is a poor seed for this prompt, although it measured 189.7 tok/s on the 905-token `decode-1stream` workload.
- The historical `layer-cold-control.heat` (sha256 c7bd580a...) was a temporary file, is gone, and no recipe for it is in
  the repository. The measured heat above is a stand-in, so the exact 200.229 case is still not reproduced.
- What remains after the seed is the step cost: 13.75 vs 13.20 ms (4.2%, 191 vs 200 tok/s), an engine/helper difference
  under investigation (old-helper swap, then `--profile-ops`).
- An arm switch inside one `bc-serve` work root fails its first start with `BC_CFG_PLAN_MISMATCH` (the stored plan no
  longer matches; the entry is removed and the next start measures). Followed up separately.
