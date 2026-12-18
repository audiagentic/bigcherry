# Qwen4 at 8-bit (IQ8R) on three or four cards: baselines, arms and the window plan

Status: design for one card window, written 2026-12-16 from existing evidence and a source read. Nothing in this document was
run by its author. The aim is single-engine speed: IQ8R + DFlash2 on three or four cards, better than one R9700. No multi-engine,
router or session-scheduling work.

## 1. Baselines that exist

| setup | model | one stream | ms/step | four streams | source |
|---|---|---|---|---|---|
| one R9700, experts tiered, depth 3 | IQ4R | 214.5 tok/s | 10.98 | 463 | single-card note, 2026-12-07, release 2050.7.0 |
| one R9700 engine, no helper | IQ4R | 154 tok/s | 16.8 | 413-416 | helper-layouts note, 2090.21.4 (same card, later release: not explained here) |
| tp2 on the two XTX, no helper | IQ4R | 239 tok/s | 10.75 | 595-604 | tp2 contexts / helper-layouts notes, 2090.13-21 |
| tp2 on the two XTX + R9700 as whole helper | IQ4R | 95 tok/s | 26.6 | 256 | helper-layouts note: helper owned every expert, flat seed |
| tp2 XTX + R9700 head helper (1024 MiB floor, derived heat) | IQ8R | 206.7 tok/s (engine) | **13.50** (2.785 tok/step) | n/a | seed-gap multi-prompt baseline, eight prompts, 2090.x |
| same, older seed arms | IQ8R | 166.7 at the floor, cold-first | 19.9 | 374.5 at six | RUM36 (older release, since superseded) |
| tp3 (XTX, XTX, R9700) | IQ4R | n/a | 12.7 against 10.8 | n/a | #2956, as quoted to me; the raw run is not in the evidence folder |
| any other three- or four-card IQ8R run | none | | | | |

- **One R9700 at IQ8R has never been measured.** The 54.2 GiB container does not fit 32 GB; experts of the 10,240
  (40 layers x 256; about 3.05 MiB each from the 1024 MiB = 336 experts figure, so about 30.5 GiB) are tiered to the host
  pool. What stays in VRAM is what the dense part (about 23.7 GiB by subtraction), KV and activations leave: roughly 3 to
  4 GiB, a tenth of the experts. The unmeasured cost is the host link: a decode step of four rows touches up to
  1,280 routes; at 3.05 MiB an expert and a link that reads at about 7 GB/s, each non-resident expert is about 0.4 ms. A
  few hundred misses a step would put the step in the hundreds of ms, not 13. That is an estimate from sizes, not a
  measurement; arm A measures it. The bar "better than one R9700" is therefore two bars: IQ8R on one R9700 (arm A, probably
  far below arm B) and IQ4R on one R9700 (214.5 tok/s, 10.98 ms).
- The shipped IQ4R tp2 config's description says "89 tok/s, 236 at 4 streams"; the current measured values are 239 and
  595-604 (10.75 ms). The description is stale.
- The IQ8R arm (B) already runs: two XTX ranks holding whole experts (split 128,128), the R9700 a head helper at 1024 MiB
  (336 experts), host pool declared 45,056 MiB and resolved to 17,099 MiB. At that floor 99.9% of routes stay on the
  engine (cold-first seed), so the helper serves almost nothing; its job is to hold experts the XTX pair cannot.
  Without a helper at IQ8R the engine would stream them from the host pool.

## 2. Arms (yamls beside this document's work folder; all IQ8R + DFlash2 depth 3 as shipped)

| arm | layout | VRAM fit | host pool | expected step |
|---|---|---|---|---|
| A | R9700 alone, tp1, tiered | dense ~23.7 GiB + KV (65,536 x 4, int8, about 2.7 GiB) + activations: about 3-4 GiB of experts resident; tight | ~27 GiB of experts not resident, so 36,864 MiB asked (estimate; the plan resolves it); n-gram table on disk | not measured; link-bound, expected far above arm B |
| B | tp2 XTX (whole experts 128,128) + R9700 head helper, 1024 MiB | measured: starts and serves | 45,056 asked, 17,099 resolved | **13.50 ms (measured)** |
| C | B + 6900 XT tail helper, budget 1024 MiB | adds a card; the tail owns the coldest leftovers | resolves lower by what the tail holds | B within noise or worse: see section 3 |
| D | tp3 whole-expert (XTX, XTX, R9700), split 86,85,85 | unknown | 24,576 asked (guess) | worse than B if it starts (+17% at IQ4R); TP3 DFlash2 geometry is marked unqualified, so a refusal is a result |
| E | four-card tensor parallel | no option exists: no Qwen4 contract for four ranks, and the 6900 XT has no engine IQR kernels (only the native IQ8R helper path) | | not buildable; the four-card options are C-type layouts (engine pair + helpers) |

Host RAM admission: a 188 GiB host with about 118 GiB available when read last (other residents: the n-gram table 20.5 GiB
for Qwen4 if in RAM, checkpoint slots, the production server). Every arm above fits at the figures asked; the resolver's
own admission is the authority and each yaml should be run through `--explain` before the window (not done here).

Step cost reference (tp2 IQ4R, 10.75 ms, per-kernel attribution from the 2026-12-14 profile): hyper-connection ops 29%
(`hc_read` 18%), dense GEMMs 22%, expert GEMMs 20%. IQ8R is 13.50: +2.75 ms for roughly doubled expert and dense bytes, which
is consistent with latency-bound kernels at 2-8 rows (the weight read is not the whole kernel time).

## 3. Why 8-bit might change the helper verdict, and what that predicts

Helper time per layer is fixed + per-route cost. The Flash-Next fits are prefill-chunk fits (tail 1.70 ms + 1.91 us a route,
XTX 0.56 ms + 0.24 us a route, 2048-row chunks) and cannot be carried to decode. In decode the helper's cost is the hand-off:
about 60 us fixed per handed-off layer plus its compute on a few dozen routes (4 rows x 8 = 32 routes at most). For a Qwen4
expert at IQ8R (about 1.4x the bytes of a Flash-Next W4 expert) the per-route cost scales to about 0.34 us on an XTX-class
card and about 2.7 us on the 6900 XT, so a 32-route layer is about 11 us (XTX) or 86 us (6900 XT) of helper compute, on top
of the 60 us.

Against that: the engine's own expert GEMM is about 54 us a layer at IQ4R on an XTX (20% of 10.75 ms over 40 layers), about 75-110 us
at IQ8R, and tp2 already halves it between the ranks. So **moving routes to a helper does not pay on compute**: the 60 us fixed
cost exceeds what a helper can save per layer, and the 6900 XT adds 86 us on its routes. What the helper changes at IQ8R is the
host link: an expert that would be read from the host pool costs about 0.4 ms (3.05 MiB at 7 GB/s) against about 70 us
through a helper that holds it. So the helper pays where it replaces host streaming, not where it replaces engine compute. That
is already how arm B behaves (the floor holds what the XTX pair cannot). More helper budget does not help: the 9,838-expert
derived budget measured 87-92 tok/s because it routes everything through the handoff. Prediction: C is B plus noise (the tail
holds cold experts that are rarely routed, and every layer it owns experts in pays the fixed cost), D is slower, A is the
loser. The 8-bit verdict therefore changes only if the XTX pair's own VRAM leaves a large overflow; the resolved host pool of
17,099 MiB says it does, about that much, and arm B's helper takes only 1 GiB of it. The measurement that answers it: how
many routes per step land on host-pool (unowned) experts in arm B, and what they cost.

## 4. Levers, in expected-gain order, and how each is measured

1. **Overflow placement (largest unknown, up to several ms).** The 17 GiB of experts neither on the XTX pair nor on the R9700 helper.
   Raise the R9700 head helper's budget stepwise (2, 4, 8, 16 GiB, hottest overflow first, engine keeping the hottest) and watch
   ms/step: in RUM36 (one release) the derived 9,838-expert budget gave 33.6 ms against 19.9 ms at the 1 GiB floor, so the optimum sits at or below the floor side; try the points between. One window,
   ms/step at one and four streams per budget; also read the helper exit log's `service` lines (PR #2963) to fit the R9700.
2. **Per-architecture derived budget.** The mechanism of #2964 works for any layout with a tail group (a share of the derived
   budget from fitted service times or a measured fraction). Qwen4 has no tail group, so no seed matches; to take the rule it
   needs (a) a layout with a tail group (arm C is that layout), (b) the helper fit lines for gfx1201 and gfx1030 from arm C's
   exit log (no fit for gfx1201 exists at all: the Flash-Next fits are gfx1100 and gfx1030), (c) window routes for the tail and
   the head at the full tail budget, entered as cache records, then one measured fraction as a seed with the curve as evidence.
   Expected gain here: small, because the tail's cold experts are barely routed.
3. **Helper share balance.** `placement.balance` / `balance_speeds_milli` exist for two equal helpers only and are refused with a
   tail; arm B has one helper, so nothing to balance. Not applicable until two head helpers exist.
4. **Prefill chunk and handoff.** Prefill at IQ8R on the XTX pair is unmeasured here (tp2 IQ4R: 4.8k tok/s at 2k, 4.3k at 64k, against 11.7k on
   one R9700). A card-free first slice is to read the prefill split for arm B from the engine's `/stats`; a window slice is
   chunk size 1024/2048/4096 with the helper on. Expected gain unknown.
5. **Draft depth.** Depth 3 stays at IQ4R (9.43 / 10.76 / 12.19 ms for 1 / 3 / 7, 1.74 / 2.71 / 2.81 tokens); at IQ8R the
   step costs +2.75 ms so depth 5 is the one untried point; expected change under 2%.

## 4a. Window 1 result and why a larger helper share is slower (2026-12-16)

Arm B at 2090.26.0, R9700 head helper budget 1 / 4 / 8 / 16 GiB, one stream (900 in, 128 out):

| helper budget | decode ms/step | 8k cold TTFT | 27k cold TTFT | layers the helper owns experts in (card-free, below) |
|---|---|---|---|---|
| 1 GiB | 13.71 | 1.45 s | 4.94 s | 3 |
| 4 GiB | 14.21 | 1.52 s | 5.19 s | 9 |
| 8 GiB | 14.80 | 1.63 s | 5.52 s | 18 |
| 16 GiB | 15.39 | 1.73 s | 5.85 s | 35 |

(Tokens per step moved between 2.38 and 2.53 with the placement, so ms/step is the comparison; four-stream figures were noisy,
two repetitions.)

Card-free reading, from the stored heat of the model (counts form, eight calibration prompts) and the 3.05 MiB an IQ8R expert takes:

- **The experts the helper holds are almost never routed.** 6,190 of the 10,240 experts have a zero count in the calibration
  set, and the coldest 5,400 carry no calibration route at all. The helper takes the cold end, so its routes per step are about
  zero (this heat is narrow, eight prompts, so real traffic reaches some of them; the share is small but not zero).
- **What grows with the budget is the number of layers the helper owns any expert in**, because cold experts sit at ties in layer
  order: 3 layers at 1 GiB, 9 at 4, 18 at 8, 35 at 16 (the same ordering the heat gives with the engine keeping its hottest).
  A layer where the helper owns an expert carries the mailbox publish, add and waits every step whether or not a row routes
  there (the graph-pruning note of the rate-gap work: layers with no helper expert skip them). The extra step cost is
  0.50 ms for 6 more layers, 0.59 ms for 9 more, 0.59 ms for 17 more: 83, 66 and 35 us a layer, 52 us on average over
  3 to 35 layers, against the roughly 60 us fixed hand-off per layer used earlier. So the slope is the per-layer fixed hand-off
  (publish, wait, merge), not compute and not link time; compute would scale with routes, which are about zero here.
- **The same fixed cost makes prefill slower** (27k TTFT +0.25 s per doubling of the budget): each prefill layer-chunk with a
  helper-owned expert pays the hand-off.
- **The floor helper itself is nearly free and nearly useless**: 3 layers at about 60 us is 0.2 ms, and it holds experts nobody
  routes to. Prediction for the no-helper arm (F): about 13.4-13.5 ms, within 0.3 ms of the 1 GiB arm, if the experts the XTX
  pair cannot hold are equally cold and stay in the host pool. A difference larger than that would mean those host-pool
  experts do get routed and the helper's hand-off beats the link.

Consequences for the levers: a helper pays only where it holds experts that are routed and would otherwise stream over the
host link. Layer-aware placement (concentrating a helper's experts in few layers, whole layers where possible) cuts the
touched-layer count for the same bytes; with the cold end it would take 16 GiB of cold experts into 21 layers instead of 35
(5,371 experts at 256 a layer), about 0.7 ms of the 1.7 ms. The helper fit for gfx1201 is still missing; arm C's exit log gives it.

The arm yamls carried a literal `<heat>` placeholder. The files in the scratch folder now hold the stored derived heat path
(`<work-root>/heat/<model-identity>-split128_128-streambench-w256-s1-8-t256.heat`, counts form, made by `measure_heat.py`); an arm
file generated by `prepare_arms.py --heat-from-store` carries the path itself. `bc-serve explain` on the four arm files exits 0;
the single `refus` line in its output is the word "refused" inside the seeded host-reserve calibration evidence text, not a
refusal.

## 5. Window plan (one window after the current Flash-Next window)

All arms one fresh start each, installed release, stock power, temperature 0, depth fixed at 3, one stream, four streams,
8k and 27k TTFT (prompt via the standard prefill workload), the eight-prompt decode workload for ms/step, `/stats` read after
each, helper exit logs kept. Order: B (control, repeat), A, then B with the helper budget stepped (lever 1), then C, then D if
the plan admits. Stop an arm on the first admission refusal and record it. Quality: KL against arm B's placement with a repeat of B as the noise floor
(a placement change is numerically different by design; text identity is not the gate).

Per-arm time: start about 5-10 min, workloads about 10 min; A only needs ten minutes if its step is in the hundreds of ms
(one prompt, 64 tokens is enough to show the order). Rough total, B x2 + A + three budget steps + C + D: about 3 hours.

## Not exercised

Nothing here ran. Every arm-A figure is an estimate from sizes. The arm yamls have not been put through the resolver
(`--explain`) and the tp3 and four-card options are unverified. The IQ8R helper's per-route cost on gfx1201 is unmeasured; the
8-bit helper times above are scaled from Flash-Next prefill fits and from the 60 us hand-off figure as given, not fitted.
