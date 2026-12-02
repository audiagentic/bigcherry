# RSC30: identical requests at temperature 0 give a few recurring alternative replies; the R9700 efficient power setting is the cause

Plan item RSC30 (mixed-card host-RAM KV tier). Runs of 2026-12-01 (UTC), one `gpu` lease per run. Build: main at b334c2d14 plus
the experiment.tier-offload patches (rad0076, rad0078 to rad0082, rad0084 and rad0085; rad0083, early publication, was not part of that build), engine sha256 cc23073238e1b944 (prefix); production release
bc-radiance-2041.2.2 where stated. Config `qwen27b-tp3-long-q8` (two gfx1100 ranks, 7900 XTX, and one gfx1201 rank, the R9700),
bf16/int8 KV, prefill governor, tier off unless stated.

## Symptom

Six conversations of about 40K tokens, six turns each, sent strictly one request at a time at temperature 0, twice in the same
server (pass A, then `reset_prefix_cache` and pass B; 36 turns a pass). The same prompts in every run. Cached-token counts
are equal in every row compared, so nothing was restored and the prefixes were reused identically. Yet some turns return a
different reply, always from a discrete small set of alternatives that recurs across starts (a turn has one usual reply and one or
two others; `variants.py` groups them). The first differing token is anywhere from token 7 to 119. A cold prompt (cached 0)
can differ, so cache reuse is not needed to see it; the host tier is not needed either (tier off differs). In a run with
differences they sit in one or two conversations of one pass, and the other pass of the same server matches the reference.

## What was run

Differences are counted per pass (36 turns) against the reference named in the last column. Reference replies and cached counts
must both match. "Efficient" is the shipped power profile; "stock" is real stock (`power: {profile: stock}`: nothing is written to
the cards); the engine log's per-card cap and voltage-offset lines and the `serve.log` apply line were checked at each start
from the arm `stockp` on (earlier arms only checked the idle cards before the start).

| Arm (tier off, serial) | Power | Starts | Starts with a difference | Differing turns (pass A, B) per start | Reference |
|---|---|---|---|---|---|
| repeat-1 (drafter on) | efficient | 1 | reference | 0, 0 | itself |
| repeat-3-off (drafter on, fresh start) | efficient | 1 | 1 | 4, 0 | repeat-1 A |
| repeat-2-verify (tier overlap 61,440 MiB, verify all) | efficient | 1 | 1 | 0, 3 | repeat-1 A |
| repeat-2-copyonly (tier overlap, verify off) | efficient | 1 | 1 | 2, 0 | repeat-1 A |
| nodraft-1..5b (drafter off, TP3) | efficient | 6 (nodraft-5 stopped after 52 replies by a session restart, rerun as 5b) | 4 (1, 3, 4, 5) | 1: 0, 5; 2: 0, 0; 3: 1, 0; 4: 5, 2; 5: 6, 1 of 16 so far; 5b: 0, 0 | nodraft-1 A |
| tp2-1..5 (cards 0,1 only, drafter off, max-model-len 45056) | efficient (XTX pair -125 mV) | 5 | 0 | 0, 0 each | tp2-1 A |
| stock-1..5 (TP3, drafter off) | NOT stock: no power key, so efficient was applied | 5 | 2 | stock-4: 0, 4; stock-5: 4, 0; others 0, 0 | stockp-1 A |
| stockp-1..5 (TP3, drafter off) | stock, verified per start | 5 | 0 | 0, 0 each | stockp-1 A |
| r97only-1..5 (XTX at stock; R9700 210 W, -100 mV, -300 MHz) | mixed | 5 | 5 | 1: 10, 0; 2: 4, 8; 3: 4, 0; 4: 5, 4; 5: 6, 0 | stockp-1 A |
| xtxonly-1..5 (XTX efficient -125 mV/2500 MHz; R9700 stock) | mixed | 5 | 0 | 0, 0 each | stockp-1 A |
| r97volt-1..5 (R9700 -100 mV only, XTX stock, 300 W) | mixed | 5 | 1 | r97volt-3: 0, 3; others 0, 0 | stockp-1 A |
| r97cap-1..5 (R9700 210 W only) | mixed | 5 | 0 | 0, 0 each | stockp-1 A |
| r97clock-1..5 (R9700 -300 MHz only) | mixed | 5 | 0 | 0, 0 each | stockp-1 A |
| r97v75-1..5 and r97v75b-1 (R9700 210 W, -75 mV, -300 MHz; XTX stock) | mixed | 6 | 0 | 0, 0 each (432 of 432 turns identical, both passes) | stockp-1 A |

Overall for the shipped efficient setting on TP3 with the drafter off: 5 of 10 complete starts differ (nodraft 1, 3 and 4 and
the efficient-by-default "stock" starts 4 and 5; nodraft-2 and 5b and stock-1, 2, 3 clean; the stopped nodraft-5 also
differed and is not counted). At real stock 0 of 5; with only the
XTX pair efficient 0 of 5; TP2 on the XTX pair at -125 mV 0 of 5.

nodraft-1 A, nodraft-2 A and stockp-1 A are identical (36/36): the usual reply is the same with and without efficient power.
The drafter is not needed (nodraft differs), the tier is not needed (tier off differs), and the host tier on does not
produce more than tier off in the small samples available (tier on 2 of 4 passes beyond the reference, tier off 1 of 3; too few
to compare rates).

## Isolation: which card, which setting

1. TP2 on the two XTX cards alone at their efficient -125 mV: 5 of 5 starts clean. TP3 differs, so the XTX undervolt alone
   does not produce it (the earlier TP2 arm removed the gfx1201 rank and set max-model-len to 45056).
2. TP3 with real stock power: 5 of 5 clean. So the effect needs a change from stock; the production default is efficient.
3. TP3, XTX efficient and R9700 stock: 5 of 5 starts, 10 of 10 passes identical to stock. TP3, R9700 efficient and XTX stock: 5 of 5
   starts differ, 7 of 10 passes, 4-10 turns of 36 per pass. The R9700's efficient settings cause it.
4. R9700 settings alone (XTX stock, 5 starts each): -100 mV only: 1 of 5 starts (3 turns of 36); 210 W only: 0 of 5; -300 MHz only:
   0 of 5. All three together: 5 of 5. So the undervolt is needed (none without it in 10 starts); the cap and clock offset make it
   much more likely (all three 5 of 5 against volt-only 1 of 5; samples are small, this is suggestive, not a measured rate).
5. R9700 at -75 mV with cap and clock offset unchanged: 6 of 6 starts clean (432 of 432 turn-passes identical to stock). The failure
   edge for this effect is between -100 and -75 mV on this card; not tested at -85 or -90.

Each start of arms 3-5 was checked from the engine log (XTX 303 W / 0 mV or -125 mV, R9700 210 W / the voltage, or 300 W /
0 mV) and from the `serve.log` apply line naming the intended values.

## The production release

Release bc-radiance-2041.2.2 with its own shipped config (no power key, so efficient is applied: `power profile default ->
efficient (apply)`) against the same release at stock power (a copy of the config with `power: {profile: stock}`). Six
conversations of about 58K tokens, six turns, two passes, raw (completions, 384 tokens) and chat (reasoning effort max); a
planted fact (a date, a setting value, an identifier) at 5%, 50% and 95% of each conversation asked on turns 4-6.

- Stock reference (prodstock-1, -2): every raw and chat reply identical across passes and across the two starts; recall 18 of 18 right
  in every pass in both modes.
- As shipped (prod-1..5): raw replies differ from prodstock-1 in 4 of 5 starts (identical turns of 36: prod-1 A 36, B 30; prod-2 A 36,
  B 31; prod-3 A 36, B 36; prod-4 A 31, B 36; prod-5 A 36, B 32). Chat mode ran in prod-1 and prod-2: prod-2 pass A has four
  replies with a different reasoning and the same final answer (20 of 24 identical); the other chat passes 24 of 24.
- Recall in every pass of every start: 18 of 18 right, 0 near, 0 wrong, 0 invalid. So the deviations reach production output
  (wording and reasoning), and no planted fact came back wrong in this sample.
- The first stock start (prodstock-0) was scored with a scorer bug and is kept only as a note: see below.

## The recall scorer bug

In raw mode the scorer took the first line of the reply as the answer; with the model's reasoning preamble that line is a
think tag, so 30 answers were scored "wrong". Fix: the answer is the text after the closing think tag, a reply cut before it is
"invalid" (not "wrong"), and the raw token limit went from 128 to 384. The affected start is kept as prodstock-0-scorerbug;
rescored offline it has 32 right, 4 cut by the old 128-token limit and 0 wrong. All results above use the fixed scorer.

## Claims made and withdrawn (chronology)

1. "Tier-on differences are a tier correctness defect." Made after one tier-off start that matched exactly. Withdrawn: a second
   tier-off start (repeat-3-off) differs, and later tier-off arms differ too. The tier is not needed.
2. "Exact reply identity is a usable pass criterion." It rested on the same single start. Withdrawn: starts of the same
   config and power differ from each other (the nodraft starts); exact identity is valid only at real stock power or where the reference's two passes agree, and
   replies are compared only at equal cached counts (a restored turn with a different cached count is "not comparable").
3. "stock-1..5 are stock." They were not: with no power key bc-serve applied efficient (serve.log said `power profile default
   -> efficient (apply)`), and the pre-start check only looked at the idle cards, which are stock before a start applies anything.
   Re-run as stockp-1..5 with an explicit stock profile and a per-start engine-log check; the script stops a series when a card
   shows a voltage offset or the 210 W cap.
4. "The second baseline of the full-size run was identical to the first" (exact-3, the large run in the companion page). It was a
   misreading of a log tail; the two baselines differ in 9 of 36 replies with nothing restored. The pass criterion for that run was
   invalid.
5. The recall scorer's 30 false "wrong" results (above).

## What each test ruled out

| Hypothesis | Test | Result |
|---|---|---|
| host tier copies change the output | tier off | differences remain (repeat-3-off, nodraft, r97only); with tier on, restored turns equal the reference at equal cached counts (companion page) |
| cache reuse is needed | cold turns (cached 0) differ | not needed |
| the drafter | drafter off | differences remain |
| verify mode | verify off | differences remain |
| the XTX undervolt | TP2 on the pair, XTX-only efficient | 0 of 10 starts |
| host memory / swap | MemAvailable, swap-out per run | swap-out 0, no engine error lines in any run |
| R9700 cap, clock offset | each alone | 0 of 5 each |

## Conclusion and its limits

The R9700 (gfx1201) efficient power setting produces the deviations: the undervolt is required (-100 mV), and with the 210 W cap
and the -300 MHz clock offset on top it deviates in 5 of 5 starts instead of 1 of 5. The XTX efficient setting does not. At -75
mV with the other two unchanged, 6 of 6 starts were clean (432 of 432 turns identical to stock).

Limits. Samples are small (5 starts each bound a rate only to about 45% at one-sided 95%); the cause is established by arm
differences, not observed in a kernel: no failing kernel or instruction is known. The R9700 -100 mV setting is the owner's
choice after a hang at -125 mV (docs/evidence/2026-11-30-r9700-undervolt-hang); the -75 mV result is 6 clean starts and the
ten-start "safe" rule is not met yet (4 more starts were not run). -85 and -90 mV were not tested. The mechanism (a numerically
different result at one operating point of the R9700, not a fault) is inferred. A card stress tool that compares kernel hashes
against a stock reference is being built for a direct test; no result yet.

## Production consequence and decision

The shipped release defaults to efficient, so some temperature-0 replies are one of a few alternatives instead of the stock reply;
planted-fact recall was right in every run. Owner decision, 2026-12-02: the shipped `efficient` profile now sets the R9700 voltage offset to -75 mV instead of -100 mV
(sclk offset -300 MHz and the 210 W cap unchanged; the XTX pair unchanged at -125 mV, 2500 MHz). It rests on 6 clean full-driver
starts at -75 mV (432 of 432 turns identical to the stock reference), against 5 of 5 deviating starts at -100 mV with the cap and
clock offset. The ten-start rule for a clean setting was not met, no candidate between -75 and -100 mV (-85, -90) was tested, the
slim serving screen was not validated (it caught the known-bad setting in 1 of 5 starts), and the kernel-level stress tools did not
flag the known-bad setting, so -75 mV is an owner decision on limited evidence, not a qualified setting. The temporary power
profiles used in these runs were removed from the work root's power profile file at the end of the testing.

## Stress tools and screens tried after the cause was isolated

All of these ran with the R9700 setting that deviates in serving (-100 mV, -300 MHz, 210 W), applied by the managed server around
an idle engine, and compared against a stock-power baseline run of the same tool.

| Tool | Stock baseline | Known-bad setting | Verdict |
|---|---|---|---|
| Steady kernel hammer (IQ8R and I8A8 GEMM, long-context i8 prefill and decode attention, 4 workers, 10 minutes) | PASS twice, mean 299 W of the 300 W cap, about 1,300 to 1,400 checks | 2 runs with usable data, 0 mismatches, mean 209 W of the 210 W cap | does not detect it |
| Burst mode (decode-shaped 28.4 ms period, duty 0.71, plus the other kernels of one step and 1 MiB link copies) | PASS twice, mean 267 W, about 21,000 checks | 3 runs, 0 mismatches, mean 204 W | does not detect it |
| Slim serving screen (first 9 requests of the reply-stability driver, pass A, with a 1 Hz power sampler beside it) | not run | 1 of 5 starts deviated (requests 5 and 8, 95 and 120 s in); 0 of 9 in the other four | too insensitive; not validated |
| Full serving driver, known-bad setting, no sampler (later the same day) | n/a | 1 of 2 starts deviated (start 2, pass A: 5 of 36 turns, one conversation); start 1 clean | the problem is less reliable to reproduce than the earlier 5 of 5 starts |

Notes for picking this up: the kernel stress tools passed the known-bad setting, so a clean result from them proves nothing about a
voltage; the serving-level driver stays the only detector. Deviations in the known-bad serving runs were found in conversations 0, 2 and 5
and once in conversation 4 (never in 1 and 3 in the earlier ten passes), with the first deviation 95 to 124 s after the first request. The
power sampler beside a run was not shown to be harmless. Two control runs of the burst tool were marked invalid by the tool's own
build-identity check because its family settings were edited during the run (counts in them are still valid: 0 mismatches).

## Open items

- Voltage between -75 and -100 mV (-85, -90) and the ten-start rule at -75 mV were not run; the worth/cost measurement (R9700 board
  watts, decode ms per step and prefill tokens per second per setting) was not run.
- No kernel or operation is identified as the one that fails. The experimental `rad0090` step probe (hashes of each rank's persistent
  buffers per step, set by a native YAML key, off by default) was built and tested without a card; it has not run on a card. Level 2
  (device-side per-operation hashes naming the operation and rank) is not built.
- A model-free `with-profile PROFILE -- CHILD` operation in bc-serve does not exist; tools run beside an idle engine that holds the
  profile and needs `gpu-headroom-mib` on the card (otherwise the child cannot allocate).
- Lease visibility: under a `gpu0,gpu1` lease bc-serve strips ROCR_VISIBLE_DEVICES, so the engine enumerates card 2 (no queues or
  VRAM on it); to be filed.

## Verification of the shipped setting

A start with no power key resolved `default` to `efficient` and applied the R9700 at 210 W, -75 mV, -300 MHz and the XTX pair at
-125 mV, 2500 MHz (serve.log apply line and the engine log's per-card lines); the stop restored stock on all four cards. The
temporary power profiles were removed from the work root's power profile file afterwards; the file then differs from its copy from
before the stage only in the two R9700 voltage lines (-100 to -75). Run-to-run sensitivity varied between days: the known-bad setting
deviated in 5 of 5 starts one day and in 1 of 2 starts of the full driver later, so a clean result for a candidate does not show a
setting is safe.

## Decision: the R9700 runs at its standard voltage (2026-12-02)

On the owner's instruction the shipped efficient profile no longer applies a voltage offset to the R9700 (gfx1201). It keeps the -300 MHz
core offset and the 210 W cap; the two 7900 XTX cards keep 2,500 MHz and -125 mV. Reason: replies at temperature 0 vary run to run under
concurrent batching and the undervolt could not be cleared as a contributor (the -75 mV setting passed six start checks, which is below the
ten-start rule; -100 mV is known to change replies). The next start applies this profile; a running server keeps the setting it started with.
