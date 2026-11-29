# RSC21: host KV tier restores on the mixed-GPU config with rad0076, and a GPU hang

Plan item RSC21. 2026-11-30, 05:47 to 07:36 AEDT, one gpu lease per run. Model and config: `qwen27b-tp3-long-q8`
(`bf16_i8` KV, two gfx1100 and one gfx1201 rank) as a scratch copy with `max-model-len: 524288`,
`prefix-cache-ttl: 0` and, per run, `memory.host-kv-mib` and the power profile. Nothing is shipped. The "lane build" is
an experiment lane on upstream v2.3.0 that adds `rad0076_tier_kernels_per_rank`; "production" is
bc-radiance-2030.12.0 as installed. Workload: three conversations on 40K-token bases, three turns each, then nine other
prompts of about 106K to 136K tokens, then three more turns each; replies are 128 greedy tokens, compared as token ids.
Per-turn values are in `summary.json`. rad0076 stays an experiment.

## What this shows, and what it does not

- With rad0076 the host tier no longer turns itself off on this config, and conversations are restored from host memory:
  three restores in each of two runs, no transfer failures.
- In the run with a VRAM-resumed baseline, the first reply after each restore was identical to the baseline in all
  three conversations, at the same cached token count.
- **Later turns are not claimed exact** (below).
- **There is no block checksum.** `RADIANCE_DEBUG_TIER_VERIFY` was set for `bc-serve`, which removes every
  `RADIANCE_*` variable from the engine's environment, and the sealed config has no way to pass it. Verify was never
  active in any run, so the absence of a mismatch line means nothing.
- One run of this build with the tier on **hung the GPUs** under efficient power. The cause is not established.

## Sizing: a host tier smaller than the VRAM pool kept nothing

A finished conversation is copied to host memory at once and a full host tier drops its least recently used entries.
The first run used `host-kv-mib: 36477` (47,643 entries, 762,288 tokens), less than the VRAM pool (937,616 tokens).
Pushing the three conversations out of VRAM needs about 810K tokens of other prompts, and by then the host copies, the
oldest entries, were already gone: `promoted 0`, `restores 0`, and the returning turns were recomputed. That run tests
nothing about restores. With copy-at-once and this eviction order, a host tier smaller than the VRAM KV pool lost the
copies before they were ever needed in this test. The later runs used `65536` MiB (1,369,568 tokens).

## Restore and replies (stock power, no concurrent requests)

`promoted 7,894` entries, `restores 3` (15.8 ms of restore time in all), `failures 0`, `host_drops 0`. The first
returning turns took 3.4, 3.7 and 2.3 s; the same prompts computed cold took about 19 s. Two baseline passes resumed
from VRAM were identical to each other (9 of 9).

Against that baseline, 4 of 9 replies after the push-out were identical: the first returning turn of each
conversation (same cached count: 41,984, 36,864 and 40,960) and one later turn. Of the five that differ, four resumed
from a different cached count than the baseline; resumed replies already differ from cold ones on this config
(`../2026-11-29-rsc21-resume-exactness`). The fifth (second conversation, last turn) had the same cached count, 40,960,
after its previous turn had resumed elsewhere, and still differs. **Its cause is not established.**

## Beside a decoding request

One request decodes all the time while the nine prompts push the conversations out and while they return.

| Run (one each, in this order) | Build | Host tier | Power | Result |
|---|---|---|---|---|
| first | lane | on | efficient | **GPU hang** at the first long prompt |
| B | production | off | efficient | completed, no hang |
| A | lane | on | stock | completed, no hang |

### The hang (about 07:03 AEDT)

The turns before the push-out and 60 s of lone decoding were normal (142 tokens/s). The first competing prompt
(135,570 tokens) then ran beside the decoding request; mixed steps ran for a while and then no queue advanced. The
engine's report named `r4d_attn_prefill_kernel` outstanding on the gfx1201 rank and
`r4d_ar_twoshot_wide_exact_kernel` (the all-reduce, which waits for its peers) on both gfx1100 ranks. After 60 s it
exited (code 70). No competing prompt had finished and no restore had been attempted.

At stop, restoring power failed on the gfx1201 card (`original shader offset missing or changed control kind`) and the
journal was kept. All cards already read their original values. `bc-serve power-recover` under a new lease reported
exact restoration and reconciled the journal and receipt. The host kernel log was not readable from the container, so
whether the driver reset a card is unknown.

**Cause: open.** B did not reproduce it with efficient power alone, and A did not reproduce it with the lane build and
host tier alone, **in one run each**. A combination of the two, or an intermittent fault of either, or an older fault
of the three-rank layout all remain possible. Neither power profile, build nor tier is cleared. In B the client ended
with an error from a missing import in the lab script after the last phase, so only the final 30 s of lone decoding was
not run; the server stopped cleanly. B and A each left the cards at their original power values.

### A and B timings: indicative only

A and B differ in build, power profile **and** host tier, with one run each. This is not an on/off comparison.

| | A (tier on, stock) | B (tier off, efficient) |
|---|---|---|
| returning turns whose conversation had left VRAM | 3.9, 4.0, 2.5 s (restored) | 21.6, 21.4, 21.9 s (recomputed) |
| whole return phase | 29 s | 84 s |
| decoder during push-out, tokens/s | 11.8 | 11.9 |
| decoder gap during push-out, p99 / max | 1.19 / 2.39 s | 1.18 / 1.66 s |
| competing prompt, mean wall time | 69.3 s | 68.7 s |

In A, all three conversations were restored (7,894 entries, no failures). Against the VRAM-resumed baseline above, the
four returning turns with an equal cached count were identical and none differed (B had one such turn, identical).

## Remaining

An on/off comparison of the tier's effect on other requests (not obtained), the hang's cause, a block checksum route if
one is wanted, and promotion of rad0076.
