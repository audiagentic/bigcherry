# Which of our features depend on the model

Source for the design in [RSC59](../../planning/completed/run-serving-configuration/RSC59.md).

**Short answer.** Our features are mostly not tied to a model. Of the 40 rows below, 5 are architecture code. The others are generic code, but each layout must switch them on, and often several layouts state the same value by hand. A text search found no model name that selects behaviour in our components. Two groups of hand-picked helper values are still labelled "flashnext launcher literals" in `manifest_writer.cpp` (owner RSC08).

Source: Radiance 2.13.0 with our production patches, and the layouts on main, read on 2026-12-25. The settings were then compared with start logs of 2.12.1 and 2.13.0: see "Check against start logs". No new runs were made. Speed figures come from the linked records.

Classes: **A** default everywhere. **B** default when a named capability is present. **C** measured for each model or card set. **D** architecture code.

"Layouts" counts the 20 files in `engines/radiance/configs`.

### Cache and conversations

| Feature | Can work when | Set today | Class | Evidence and gaps |
|---|---|---|---|---|
| Prefix cache, snapshots | the model has paged KV; snapshots need linear state or a sliding window | on by default | A, done | Slot count is derived |
| RAM cache size (`host-kv-mib`) | the prefix cache has a paged group | A fixed 12,288 MiB when not stated (`serving.cpp`). `auto`, 1.5 times the VRAM cache, must be stated. Five layouts set 0 | A: `auto` as the default | The three Qwen4 layouts, flashnext-r9700 and qwen27b-tp3-long-q8-bf16 are off with no reason given. 12 GiB is a hand-picked figure and holds less than one session of a million tokens. RSC49 row 1. Corrected later on 25 December: Flash-Next pools are now 524,288 tokens, so `auto` gives 786,432 and the fixed 12 GiB holds more (854,436 to 904,328 with int8). Those layouts must state 12,288 when `auto` becomes the default |
| Cache method `overlap` | a RAM cache | 3 layouts; default `copy-all` | A | RSC44 step 7 makes it the only method. Decode p99 was about 6 ms longer with the RAM cache, cause unknown ([RSC30](../../planning/completed/run-serving-configuration/RSC30.md)) |
| Resume at the nearest snapshot | snapshots | 17 layouts; default `exact` | A | On the 27B `exact` did not make a resumed reply equal a cold one: 13 of 24 equal, against 14 of 24 with `nearest` ([record](../2026-11-29-rsc21-resume-exactness/README.md)) |
| Drafter window kept in the snapshot | block drafter with its own window, and linear state | 4 layouts; default off | B | 27B, turns at 262K to 327K: first token 2.95 to 1.42 s, cold prompts and decode unchanged ([record](../2026-11-29-rsc21-draft-window-long/README.md)). About 5 MiB a slot and card |
| Early prefix publication | prefix cache | 3 layouts; default off | A, not yet | One smoke check: 25 % fewer tokens computed, but the second of four requests was slower, 36.0 against 29.0 s ([record](../2026-12-02-rsc30-production-enable/README.md)) |
| Snapshot interval | snapshots | 14 layouts say 4096; default 2048 | C | Trades host memory against tokens read again. RSC44 |
| 16/8 cache format | the model reports it (`kv_layout_ok`), and each card has a GPU row for its head count | 5 layouts; default bf16 | B for "can", C for "use" | Takes 1.52 times the memory of 8/8. A stated format without support refuses the start. RSC46 |
| Largest cache without a speed cost | experts or memory to trade | a number in the layout | C | RSC53 |

### Prompts

| Feature | Can work when | Set today | Class | Evidence and gaps |
|---|---|---|---|---|
| Pipelined prefill, the rule | two engine cards, or three with `tp-ownership` | `auto` is the default and already acts on the 27B and Glimmer | A, done | The four 27B layouts that say `on` get nothing extra. 15 to 19 % sooner first token on three cards ([VTP14](../../planning/completed/run-dense-27b-virtual-tp/VTP14.md)) |
| Pipelined prefill, the step code | the model code has a two-piece step | 27B, Glimmer. Qwen4 and Flash-Next only on three or more cards. NemoChonk: none | D | NCK24, RSC49 row 8. The rule is copied into two model files |
| Narrowest pipelined step | as above | 256 on the four 27B layouts; default 1,024 | A | 512 changed nothing measurable (VTP14). 256 was not compared on its own |
| Prefill interleave | requests decoding beside a prompt | eight layouts differ from 0.25 | C | A trade. Glimmer on two cards at `auto:1`: running replies finished in 16 to 19 s, not 30 s, but eight-request throughput fell from 282-304 to 268-269 tok/s ([RUM66](../RUM66/README.md)) |
| Prefill governor | several prompts waiting | 2 layouts | C | ENG18 decides if it stays |

### Drafting

| Feature | Can work when | Set today | Class | Evidence and gaps |
|---|---|---|---|---|
| Draft depth | a drafter in the container | stated in all 20; `auto` takes the model code's value | B exists | Shorter than `auto` on some block drafters; ENG22 |
| Prompt lookup beside the draft head (`draft-hybrid`) | a chain drafter | off in 7 layouts; default on | B: off for block drafters | On blocks issuing the next step ahead. With it off, easy prompts at 8 streams: 27B 557 to 696 tok/s, Qwen4 654 to 744, Glimmer 533 to 562 ([RUM64](../RUM64/README.md)). On NemoChonk's serial head, on is 2 to 5 % faster alone; off is 1 to 3 % faster at eight |
| Block verification of drafts | the drafter gives its probabilities (coupling) | 3 layouts | B | Glimmer at temperature 1: +6 % tok/s alone, +9 % at four; none at temperature 0 ([record](../2026-12-22-glimmer-draft-verify-block/README.md)). Other sampled tokens for a fixed seed. Refuses the start without coupling |
| Adaptive draft window | a drafter | 2 layouts | C | Can change greedy text by rounding. ENG22 |
| Short block under load (`draft-short-from`) | a block drafter that has a short block | 1 layout; `auto` exists | C | ENG22 |

### Cards, exchange and placement

| Feature | Can work when | Set today | Class | Evidence and gaps |
|---|---|---|---|---|
| Exchange over host memory (`p2p`) | two engine cards | off in 11 layouts; `auto` asks the driver | A after one check | `auto` gives the same result where the driver reports no peer access. Confirm from one start report before removing the lines |
| Exact exchange (`tp-wire`) | two engine cards | default. 10 layouts repeat it | A, done | **qwen27b-2xtx still uses the lossy `wht6`**, against the owner's rule on lossy speed-ups |
| All-reduce tuning (`tune-pin`) | two or more XTX | 6 layouts, by hand | B: by card set | Five of the six are the same text, for three different models. It follows the cards and links, not the model |
| Uneven split (`tp-ownership`) | cards of different size or speed | 5 layouts, by hand | C, to be computed | From head counts, widths and card speed |
| Expert split | experts, two or more engine cards | 2 layouts | C | RSC53 |
| Helper cards | any mixture-of-experts model: experts that do not fit, and a helper kernel for the weight format | 9 layouts | C to use them; the rest follows by B | See "Helpers" below |
| Helper combine | two or more helpers and CPU support | 5 layouts; default off | B | Acts from 256 rows. Neither its gain nor its effect on quality is measured |
| Helper prequeue | a helper with IQ8R, IQR or W4NL64 experts, dedicated small lanes, no live moves | `auto` is the default | B | Falls back lane by lane when it cannot be prepared. Faster alone, slower at eight clients on one layout: see below |
| Expert order on helpers | helpers | a heat file in the Flash-Next layouts; `learned-placement` is off | A: learned | The learned order needs no file per model. Same step time on flashnext-4gpu ([record](../../reference/engines/radiance/LIVE_PLACEMENT.md)) |
| Live expert moves | helpers and a calibration record | off | C | Turns prequeue off. RUM57 |
| N-gram table place | a model with the table | 8 layouts; `auto` exists | B exists | `auto` takes card, then RAM, then disk |
| Vision tower in RAM | a vision tower | 3 layouts; `auto` exists | B exists | Frees card memory for cache |
| Power profile | card type | 3 layouts say `stock` | C, by card | Not a model property |
| Reasoning effort names | the chat template has levels | 19 layouts, by hand | B | The engine already checks the target names against the template |

### Kernels and model code

| Feature | Set today | Class | Evidence and gaps |
|---|---|---|---|
| Kernel libraries and their order | eight different lists in 20 layouts | A | The order changes which kernel runs. One derived list for each card type would do; compare the chosen rows before replacing any list |
| Attention and cache rows | chosen by head size, heads per cache head, page and format | B by shape | A missing GPU row can silently become a CPU row (RSC46) |
| Expert, dense and exchange rows | chosen by weight format and width | B by shape | Same |
| Qwen4 device tables, GDN update, hidden-state read | automatic | D | |
| Reply parsers | automatic from the template or model | D | |
| Ownership declared by each model (rad0018, 0019, 0101, 0121, 0125, 0126) | automatic with `tp-ownership` | D | Shared part in `arch/common` |
| Model builders | in each model's code | D | |

### What this says about new models

A new model today starts with: prefix cache, snapshots, a RAM cache of fixed size, interleave at 0.25, exact exchange, `auto` placement and drafting depth. It misses nearest resume, the drafter window, `overlap`, block verification, the exchange tuning and the effort names. It also gets hybrid lookup when it has a block drafter, which slowed all three models we measured.


## Four mechanisms, by architecture

| Mechanism | Where the code is | Can have it now | What blocks the others |
|---|---|---|---|
| Prefill interleave | scheduler | every text model; on by default | Nothing. It is 0 for generators, for scoring and under `--deterministic`, by design |
| Prefill governor | scheduler (rad0036) | every text model; off by default | Nothing technical. Its numbers are fixed by hand: 16,384 tokens counts as long, 120 s as too old |
| Helper prequeue | helper process | Flash-Next (W4NL64), Qwen4 (IQ8R and IQR) | See the next section |
| Pipelined prefill | each model's own step code | see below | A step written in pieces, model by model |

Pipelined prefill needs an exchange between engine cards. With one engine card there is nothing to overlap, so eight of the ten Flash-Next layouts and qwen4-r9700-iq4r cannot gain from it.

| Architecture | Two-piece step | State |
|---|---|---|
| 27B (`qwen35_fp8`, dense) | yes | On at two cards, and at three with an uneven split. One prompt, several prompts, and prompts beside decoding |
| Glimmer (`museglimmer`) | yes, a second copy of the same schedule | Same rule. Needs the exact exchange |
| Qwen4 and Flash-Next (`qwen4exp_fp8`) | yes, a third version, any number of pieces | Never runs on two cards: there the exchange is fused into the write of the hidden state at every width. It also needs a step wider than one snapshot interval, which no layout sets |
| NemoChonk (`mistrallarge5`) | no | NCK24. Several streams, a routed and a shared expert part, and conditional gathers |
| All others | no | About 30 more model folders contain exchange code between cards. None has a two-piece step that we found. `hyv4flash` has some of the parts |

The setting is read by these three model files only. NemoChonk accepts it and ignores it.

## Helpers: a feature of every mixture-of-experts model

The hand-off sits in the shared expert block (`rad_block_moe_q.h`), which 17 model folders use directly or through their own block. So it is not Flash-Next's. Mailbox, lanes, combine, expert order and memory budget do not know the model. What differs is the expert's weight format and its arithmetic. Only Flash-Next, Qwen4 and NemoChonk have served with a helper.

| | Flash-Next | Qwen4 | NemoChonk | DeepSeek |
|---|---|---|---|---|
| Expert format | W4NL64 | IQR, IQ8R | MXFP4, no gate | IQ2_XXS in the container we had |
| Helper on RX 7900 XTX, R9700 | works | works | kernels listed | listed, not served |
| Helper on RX 6900 XT | works | IQR works but very slow: 178 ms a step. A bounded launch is merged as an experiment (KSR12), not measured again. IQ8R: a kernel exists, not tried | worked, slower. Its four kernels are held in the experimental library, so the release refuses it | no kernel |
| Prequeue | on | on | format not accepted. The hand-off sends BF16 rows, not the coded pair that prequeue fills | same as NemoChonk |
| Expert lists | one range | one range | one range | Containers with IQR, int8 or MXFP4 experts number them by a list, which the hand-off refuses |
| Is a helper useful now | yes, experts do not fit | only when the cache pushes experts out. RSC58 measures it | no: all experts fit, and a step rose from 11.25 to 11.85-12.22 ms | unknown. The store holds only its metadata, not its weights, and the owner deferred it |

Two more limits hold for all: an expert with biases is refused, and all layers must use one kind of expert arithmetic.

**Prequeue is not a plain gain.** On Qwen4 IQ8R with two XTX and an R9700 helper, one client went from 20.05 to 15.5 ms a step, but eight clients fell from 444 to 334-342 tok/s. Large requests start about 250 us late while small lanes hold queued work ([record](../2026-12-24-qwen4-helper-prequeue/README.md)). On Qwen4 IQR with an XTX helper it was better at both: 18.7 to 13.7 ms, and 524-555 to 652-655 tok/s.

## Every feature on every model

Read with the engine defaults filled in, so an unset key is not counted as off. The 20 layouts are grouped where they agree.

**on**: acting or set. **default**: on without being stated. **GAP**: this model can use it and it is off. **blocked**: something is missing. **-**: does not apply.

| Feature | 27B (4 layouts) | Glimmer (2) | NemoChonk (1) | Qwen4 (3) | Flash-Next, R9700 engine (8) | Flash-Next, two XTX (2) |
|---|---|---|---|---|---|---|
| RAM cache | on in 3; **GAP** on the bf16 layout: set to 0 | on | on | **GAP**: set to 0 | fixed 12 GiB; **GAP** on flashnext-r9700: set to 0 | fixed 12 GiB |
| `overlap` cache method | on in 3 | **GAP** | **GAP** | with the RAM cache | **GAP** | **GAP** |
| Nearest resume | on | **GAP** | **GAP** | on | on | on |
| Drafter window in snapshots | on | default (its own window) | - serial head | **GAP** | - serial head | - serial head |
| Early publication | on in 3 | **GAP** | **GAP** | **GAP** | **GAP** | **GAP** |
| 16/8 cache | on in 3; bf16 on purpose in 1 | two cards on; three cards blocked: kernels (GLM09) | blocked: kernels under test (NCK25) | R9700: can, but holds 710,892 tokens and not 1,058,552. Two XTX blocked: kernels | on in one test layout; can in the others at 1.52 times the memory | blocked: kernels, #3756 |
| Pipelined prefill | on | default | blocked: code (NCK24) | one card -; two cards blocked: fused exchange | - one engine card | blocked: fused exchange |
| Prefill interleave | default, or 2 on the two long layouts | on | on | default | default; **GAP** on the three that say 0 | default |
| Prefill governor | on in the 2 long layouts | can; not proposed | can; not proposed | can; not proposed | can; not proposed | can; not proposed |
| Hybrid lookup off (block drafter) | on | on | - serial head: keep lookup | **GAP** on the two IQ4R layouts | - serial head: compare | - serial head: compare |
| Block verification | **GAP** | on | on | **GAP** | **GAP** | **GAP** |
| Adaptive draft window | can; measure | can; measure | on | on for the R9700; can on two XTX | can; measure | can; measure |
| Exchange tuning | on for three cards; **GAP** on qwen27b-2xtx | on | on | **GAP** on two XTX | - | **GAP** |
| Uneven split between cards | on in 3; - on two equal cards | on three cards | on | blocked: the model code does not declare it | - one engine card | blocked: same |
| Exact exchange | on in 3; qwen27b-2xtx uses the lossy `wht6` | on | on | on | - | on |
| Helper cards | - dense | - dense | can; slower, all experts fit | can; useful only when experts overflow (RSC58) | on in 7 | on |
| Prequeue | - | - | blocked: format | default when helpers are used | default | default |
| Combine | - | - | needs two helpers | needs two helpers | on in 4; **GAP** on 2xtx, rdna2-head, rdna2-tail | on in one; the other has one helper |
| Learned expert order | - | - | only with helpers | only with helpers | **GAP** | **GAP** |

DeepSeek has no layout and no weights in the store, so it is left out here.

"GAP" says the model can use the feature. It does not say that it will be faster.

## Check against start logs

The newest served start for each model, number of engine cards and cache format, from 2.13.0 where there is one and otherwise 2.12.1. Several are starts of test copies, so they confirm how a feature acts, not every line of a shipped layout.

| Model and engine cards | Engine | What the log shows |
|---|---|---|
| 27B, three cards, 16/8 | 2.13.0 | Pipelined prefill acts from 256 rows. Drafter window in snapshots, `overlap`, governor `budget`, interleave 2, lookup off. No coupling |
| 27B, three cards, bf16 | 2.12.1 | Same, with the RAM cache off |
| 27B, two XTX | 2.12.1 | Pipelined prefill acts. The lossy `wht6` exchange is in force, with a warning |
| Glimmer, two and three cards | 2.13.0 | Pipelined prefill acts from 1,024 rows without being stated. Coupling acts. Its drafter window rides in the snapshots without the option. RAM cache copies at once, so not `overlap` |
| NemoChonk, three cards | 2.13.0 | Coupling acts. Pipelined prefill is stated off. RAM cache copies at once |
| Qwen4, R9700, and two XTX IQ8R | 2.13.0 | RAM cache off. No drafter window in the snapshots, no pipelining, no coupling |
| Qwen4, two XTX IQ4R | 2.12.1 | Same, and hybrid lookup is on |
| Flash-Next, two XTX with two helpers | 2.13.0 | Combine and prequeue are on. No pipelining, no coupling. RAM cache copies at once |
| Flash-Next, R9700 alone | 2.13.0 | RAM cache off, interleave 0.25 |
| Flash-Next, R9700 with helpers | 2.12.1 | Combine is on, interleave off |

The logs corrected one entry: without a stated size the RAM cache is 12,288 MiB, not `auto`. NemoChonk's page still says to leave its RAM cache at 0, but the cache is on and starts. Two entries could not be confirmed:

- **Exchange tuning.** The start report prints only the name of the variable that carries it (`RADIANCE_TUNE`), not its value or whether a kernel used it.
- **`p2p: auto`.** Every start had it stated as off.

`feature-states.v1.json` is written from the config before the engine starts. It shows what was asked for, so it was not used as proof.

## What to switch on, in order

Each trial uses a test copy of a layout. The shipped layouts change only on the owner's order. Unless a row says otherwise: one build, order A B B A, one key changed, at 1, 4 and 8 clients plus a cold 32K prompt. **Stop** when any load is slower than the spread of the two old runs.

Rules for trials 3 to 12, added after a second review on 25 December:

- A B B A means four separate starts of the engine. In each, the same start-up request is finished before anything is measured, and the warm-up is the same.
- Cold texts differ from each other, so no prompt hits the cache by accident. Several rounds in each start; the spread inside a start and between starts are given apart.
- Report the settings in force from the start log, drafted and accepted tokens a step, ms a step beside tokens a second, cache size and where the experts are. Draft length follows the step time, so tokens a second alone can mislead.
- First prove that the feature did something (a counter, a kernel or a log line). Without that proof the trial is stopped and has no result.
- A gain inside the spread of the two old runs is not a gain. A loss that appears in both new runs stops the trial.
- Layouts with one engine card run only on a build with the RSC61 fix, or with a check of each start: a slow start there hides every other difference.

| # | Trial | Layouts | Keys | Extra check | Why here |
|---|---|---|---|---|---|
| 1 | RAM cache and drafter window | three Qwen4; RAM cache alone on flashnext-r9700 and qwen27b-tp3-long-q8-bf16 | `memory.host-kv-mib: auto`, then `checkpoint-draft-window: true` as a second arm | A 35K conversation pushed off the card comes back from RAM: counter above 0, first token at least five times sooner, same reply as without eviction. Second arm: no drafter refill | Largest gain for returning users. Assigned to bigcherry-2 under RSC49: agree first who runs it |
| 2 | Hybrid lookup off | qwen4-r9700-iq4r, qwen4-tp2-xtx-iq4r | `draft-hybrid: "off"` | Easy, repeated text at 8 clients, where lookup hurt most | Short run, known mechanism |
| 3 | Nearest resume | both Glimmer, NemoChonk | `prefix-resume: nearest` | The prompt must resume away from a 2,048-token boundary and deeper than with `exact`, shown by the cached tokens. `exact` and `nearest` are each compared with a cold run at the same step size, with cold at another step size as control. The KL tool cannot score behind a cache hit; log-probabilities of the chosen tokens take its place. Planted facts in every turn. The owner approved this only if replies stay correct | Already assigned to bigcherry-4; the full rule was fixed before the first run |
| 4 | Exchange tuning | qwen4-tp2-xtx-iq8r, flashnext-tp2xtx, qwen27b-2xtx | the two-XTX `tune-pin` of glimmer15-tp2-xtx-iq8r | Kernel trace first, for each layout: these models may use fused exchange kernels that the setting does not reach. The trace must show that the exchange itself runs with the new values. If not, stop | Glimmer gained 5.5 % on a 32K prompt |
| 5 | Exact exchange | qwen27b-2xtx | `tp-wire: exact` | Speed cost only, as pairs of `wht6` and `exact`; the output is the reference. A slower result does not bring `wht6` back | Owner's rule on lossy speed-ups |
| 6 | Block verification | qwen27b-tp3-long-q8, qwen4-tp2-xtx-iq8r, flashnext-4gpu | `draft-verify: block` | Does it start: the 27B drafts a tree, and coupling follows single chains. The log must show that coupling is on; a layout that does not support it is skipped. Both arms with the same number of drafts at every number of clients, and `draft-short-from` and the tree shape unchanged; temperature 1 and 0; several seeds. Count accepted drafts a step | ENG22 has the scripts |
| 7 | Interleave at the default | flashnext-4gpu | remove `prefill-interleave: 0` | The same 32K prompt joins after all four running replies have given their first token. Its first token, the longest pause of the four, total tok/s and the time until all are done | A trade: show both figures to the owner |
| 8 | Combine | flashnext-2xtx-rdna2-tail | `helper.combine: true` | Copy of this layout with that one key changed. Do not use flashnext-2xtx-rdna2-tail-combine: it also turns interleave off and has another heat file. The counter must rise in steps of 256 rows or more; KL with such steps, never done so far | Also proves the default |
| 9 | Learned expert order | flashnext-4gpu | Three arms: today's heat file; no file and no learning; `handoff.learned-placement: on` without a file | A state folder for each arm. The same training texts in all arms, other texts for the comparison. The owner map must have changed in the learned arm. Training time is reported apart. The middle arm shows what removing the file costs by itself | Removes the file per model |
| 10 | `overlap` | flashnext-4gpu, glimmer15-tp2-xtx-iq8r, nemochonk-tp3-xtx | `kv-cache-method: overlap` | Returns under pressure; decode p99, which rose about 6 ms on the 27B | RSC44 step 7 |
| 11 | Early publication | qwen27b-tp3-long-q8 first, on against off | `prefix-cache-early-publish` | At least 20 staggered requests with one head; first token of every request | One request of four was slower. Other models only if this passes |
| 12 | Adaptive window | 27B, Glimmer, Flash-Next, Qwen4 on two XTX | `draft-window: adaptive` | ENG22 | Last: changes rounding |

Not card trials, because code is missing: 16/8 on two XTX (#3756), on three-card Glimmer (GLM09) and NemoChonk (NCK25); pipelined prefill on NemoChonk (NCK24), Qwen4 and Flash-Next.

## Limits of this page

Read from source, layouts and existing start logs, not from new runs. The count of model folders comes from a text search. "Kernels listed" means that `archs.yaml` names the format for the card; it does not show a served start.
