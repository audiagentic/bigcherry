# RUM22: DeepSeek IQ2 start canary on radiance 2090.5.0 (2026-12-12)

One DeepSeek IQ2 start through `bc-serve` on the installed 2090.5.0 (two RDNA3 ranks, an R9700 head helper and a 6900 XT tail helper), with the
explicit diagnostic helper budgets of the 2090.3.1 diagnostic canary (docs/evidence/2026-12-11-rum22-canary). Production was stopped for the run
(about 5 minutes) and restarted on the same release afterwards.

| stage | 2090.3.1 | 2090.5.0 |
|---|---|---|
| offline admission (`explain`) | passes | passes |
| helper measuring passes (head, tail) | start refused at the tail helper budget without explicit budgets; with them, 17 ops had no gfx1100 kernel | both helpers measured; no missing-op refusal |
| engine up, `/health` | not reached | reached |
| first request (5-token prompt, one token generated, 0.47 s) | not reached | token generated, request ends `finish=error` |

What failed: the start canary asks for a token's logprobs and the engine answers HTTP 500, "the logprobs of a token it generated could not be
computed (called in the wrong phase)". The gfx1100 rows added by the DeepSeek rows change (libr3d-bc ds41 groups) are therefore present and ran the
first prefill and decode step on the ranks; no op is reported missing. The failure is an engine-side logprobs phase error on the DeepSeek
architecture, not a kernel-row refusal.

Not shown: correctness of the generated token against a reference (rad-kbench cannot record a DeepSeek fixture from this container: its declare
refuses the MXFP4 experts). Next: find why the DeepSeek decode step reports the logprobs phase wrong (owner: RUM22 serving), then repeat the canary
with a plain completion and compare its text.
