# rad0140_rsc61_xp_idle

## Summary

While every expert this card computes itself is on the card, the next-layer expert prefetch makes no prediction and puts nothing on its queue;
when one leaves the card it goes on where it was.
Layers passed that way count toward its rest like predictions of which nothing was used, so the rest comes when it did before. Its queue parks a barrier at every routed layer, which slows a compute
queue that shares its pipe: on qwen4-r9700-iq4r a start was 53 % slower in its first prompts with nothing to fetch (RSC61). Replies do not change.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: qwen4-r9700-iq4r (R9700 engine, experts all on the card): 256-token prompts, 1, 4 and 8 clients, RAM cache on and off.
Model: flashnext-r9700 (experts in host memory, so the prefetch works there: 13890 copies planned in a run) and flashnext-4gpu (every expert the engine card computes is on a card, so the prefetch is idle: 9 copies planned at the start; this shows no harm, not a working prefetch): start checks and 1, 4 and 8 clients.
Mechanics: component tests pass on main plus the patch (9a2d5fe68). Its host tests compiled and ran only after #3803 merged (#3805 fixed the one that did not compile).
Activation: in the card logs the prefetch is judged and rests as in the release; 34 checked second closed passes over 23 starts, 0 with work pending. Not covered: repeated recalls within one run, recalls from host memory only.
Identity: known answers on the build with this patch and the cache off (build c8052855): 14 of 14 long and 14 of 14 short on flashnext-r9700, 0 faults. The patch changes when predictions are made, no kernel computes differently.
A/B: qwen4-r9700-iq4r, 1 client first (B3), new against release 2130.1.0 with the RAM cache on in both: 4 clients -0.67 to +0.50 %, 8 clients -1.30 to -0.03 % a step at equal drafts, across both slopes and orders; no slow start in 8 starts with the cache on. With load starting at 4 clients (B2) the pooled rule as first written was MISSED (+2.8 % at the design slope, +1.3 % at the fitted slope, limit 1.5 %); at equal cache state it was +0.5 / -0.7 %. Turning the cache on costs about 4 % at 4 clients there, in both builds. flashnext-4gpu 19.3 / 49.6-51.5 / 62.6-64.9 ms a step at 1 / 4 / 8 clients (the old build in run E: 19.3 / 49.7 / 63.0), flashnext-r9700 the same share of used copies as the release. docs/planning/completed/run-serving-configuration/RSC61.md
