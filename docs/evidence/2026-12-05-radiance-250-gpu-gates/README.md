# Radiance 2.5.0 bump: GPU gates (2026-12-05/06 AEDT)

Build of the bump branch at `6a7510c66` (build `685704c5`), run from `<work-root>`, with private run and work
directories and the bump branch's configs. Nothing was installed or released.

## Kernel selftests

| Library (card) | Result |
|---|---|
| libr4d (gfx1201) | 590 rows, 6 fail: the six b16 `attn_decode` "scratch at declare" checks |
| libr3 (gfx1100) | 586 rows, 11 fail: those six, and five that fail identically on the 2.4.1 libr3 (below) |
| libr2 (gfx1030) | `rad-kbench` against libref: 2042 of 2042 |
| libr2_generic (gfx1030) | `rad-kbench` against libref: 1941 of 1941 |

The six b16 failures were a gap in the check (it built an E4M3 cache for rows it did not know); with the rad0042
diagnostic's fix they pass. The stock selftest cannot load libr2: it asks for 14 test hooks libr2 does not export
(the same on 2.4.1), and it selects gfx12 cards only.

### libr3 failures that predate 2.5.0 (recorded, not worked on)

- `moe_gemm_mxfp4a8`: two cases with exceptional token values.
- `attn_decode_h128_gqa16_i8`, `attn_decode_h128_gqa16_bf16kv`, `attn_decode_h128_gqa8_bf16kv`: verify rows are not
  bit-equal to the same rows decoded one at a time.
- `moe_gemm_iqr`: not testable on gfx11, because the dense row the check compares against is absent from libr3.

Two harness defects were fixed to run the libr3 selftest at all: `r3_selftest` did not build against 2.5.0
(`tests/selftest_util.h`), and it loaded the gfx1201-only `libgeneric.so` (19 rows segfaulted).

## Engine starts

Temperature 0, four short prompts (the third hides a passphrase in about 700 tokens). All stopped cleanly with no
faults.

| Model and layout | Ready | Correct | Notes |
|---|---|---|---|
| Flash-Next, four cards | 312 s | 4/4 | all three helpers served |
| DeepSeek V4.1 Flash IQ2, two ranks + gfx1201 and gfx1030 helpers | 233 s | 4/4 | passphrase prompt took 31.7 s to first token; no 2.4 timing to compare |
| Qwen3.8-27B, three ranks, 8 sessions, int8 KV | 80 s | 4/4 | run on power profile `stock`; `efficient` is untested here |
| Qwen4-35B (no converter bridge), two ranks + two helpers | 164 s | 3/4 | the model refuses the passphrase prompt as prompt injection, as on 2.4 |

The DeepSeek start first failed: the gfx1201 helper looked for `libr4d_generic.so`. Fixed in `436e9a39f`; the start
above used the build above with only `r3_moe_worker` relinked, so a rebuild is needed before an install or release.

## Flash-Next parity

`flashnext-parity.sh measure`, two launches per arm, stock power, live policy off. The control is a local build of
`bc-radiance-2041.20.0` (Radiance 2.4.1, build `46cb2da6`) measured in the same session with the same script and config.

- Decode: level. ms/step -0.1% (1 stream), -1.5% (6 streams), +0.9 to +1.3% (long context), +2.5% (8 sessions, with
  2.1% more tokens per step; allowance 2.4%).
- Prefill and first token: about 1% slower. Document prefill -0.1%, long prefill -1.2% and -1.0%, cold first token
  +0.8%, 8-session first token +0.7%.

The gate reports FAIL on these small margins (`parity-vs-2041.20.0.txt`). Against the committed 2.3.0 baseline decode is
level or better and similar margins are flagged (`parity-vs-2.3.0-baseline.txt`).

A local build needs `BIGCHERRY_CONFIGS` set for the parity script. The 2.4.1 control build reads `archs.yaml` from the
worktree it was built in.
