# Radiance 2.7.0 bump: hardware set (2026-12-09)

Old: installed bc-radiance 2060.8.3 (Radiance 2.6.0), run from a scratch copy. New: the bump's lane build
(Radiance v2.7.0, patch set of this branch). Same session, `gpu` lease held per run, stock power profile.
Output of each run is under `<work-root>` scratch; the numbers below are the evidence.

## Own rows

`accept --only libr3d-bc-own-rows` on a 7900 XTX: exit 0, output identical.

## 27B (qwen27b-tp3-long-q8: two 7900 XTX + R9700, 7 drafts, `draft-short-from: 2`)

Two launches per arm, interleaved both ways. Engine decode tok/s (aggregate for 6 streams):

| Workload | old | new | note |
|---|---|---|---|
| decode-1stream engine tok/s | 202.4, 202.4 | 200.8, 200.6 | -0.8%, same in both orders |
| decode-6stream aggregate tok/s | 319.4, 319.4 | 320.7, 320.7 | +0.4% |
| prefill-doc-44k tok/s | 2409, 2276 | 2302, 2288 | inside the old arms' spread |
| cold-27k-ttft ms | 11243, 11177 | 11237, 11185 | identical |

7-draft check on the new build: `num-speculative-tokens: 7` reaches 200.7 engine tok/s at one stream against
155.3 with 3 drafts (+29%); at 6 streams, where `draft-short-from: 2` drops to 3 drafts, 7-draft and 3-draft agree
(320.7 vs 322.0). The #2522 settings hold on 2.7.0.

Greedy text, four prompts of 200 tokens each: identical on old and new. Long context: six requests of 147,7xx
prompt tokens over 7.8 minutes on the new build, no fault or stall, 77-79 s each; the first request's text
matches the old build.

## Qwen4-35B (decode-1stream, two launches per arm)

| Config | old engine tok/s | new engine tok/s |
|---|---|---|
| qwen4-r9700-iq4r (gfx1201) | 146.1, 147.8 | 259.1, 259.2 (+77%) |
| qwen4-tp2-xtx-iq4r (gfx1100) | 250.6, 250.4 | 247.9, 247.7 (-1.1%) |

Greedy text, four prompts each: 7 of 8 identical; one completion per config diverges mid-text into an equally
fluent continuation (near-tie flip), so the text is not bit-identical on Qwen4.

## Flash-Next (flashnext-parity.sh, one launch per build, old first)

decode1 ms/step 24.64 -> 24.24; decode6 46.04 -> 46.75 (acceptance 0.719 -> 0.736); long7/long8 26.45/26.27 ->
26.25/25.86; sess8 26.58 -> 26.03; doc prefill 3683 -> 3662 tok/s. No signal, so the three-launch parity was not run.

## DeepSeek 4.1

Does not fit this host (pinned host memory; RUM22). `bc-serve explain` of the RUM22 TP2 layout is identical on
both builds.

## Not run

27B KLD against the stored reference and the three-launch Flash-Next parity: the owner's rule is canary first,
full test only on a signal, and the canaries show none (27B text identical, own rows identical).

## gfx1100 decode -1%: accepted with reason (2026-12-09)

The -0.8% (27B) and -1.1% (Qwen4 XTX pair) on gfx1100 1-stream decode are accepted for 2.7.0. Reason: dispatch-timestamp ABBA (docs/evidence/2026-12-09-gfx1100-decode-follow-up) shows the extra pass time (+0.7 to +1.1%) spread thinly over memory-bound kernels whose code did not change, with unchanged dispatch gaps and no change in our rows; 2.7.0 brings other gains (gfx1201 Qwen4 +77%). Per-kernel table for comparing a later pin (us per decode pass, Qwen4 XTX pair, card 0, mean of two launches): hc_read_g_down 3745.8 -> 3892.2; hc_up_w 4578.3 -> 4705.8; gemm_i8_kpar 6952.6 -> 7064.3; ar_hc_write 1789.5 -> 1864.4; gdn_recurrent_update 864.8 -> 925.6; moe_iqr 5434.9 -> 5416.1.
