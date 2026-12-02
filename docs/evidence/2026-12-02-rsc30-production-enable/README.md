# RSC30: the host RAM KV cache and early prefix publication enabled in the shipped 27B configs

2026-12-02. Release bc-radiance-2041.6.0 (archive 2238f491), installed natively; Gate E passed (flashnext-4gpu to running 198 s,
qwen27b-tp3-q8 23 s). The release promotes rad0076, rad0078 to rad0083 into the production patch set and switches the eight
measured Qwen3.8-27B configs to `memory.host-kv-mib: auto`, `kv-cache-method: overlap` and `prefix-cache-early-publish: true`. It was
enabled on the owner's direction without further qualification runs. What had been measured before is in
`../2026-12-02-rsc30-ram-cache-fullsize/` and `../2026-12-02-rsc30-reply-stability/`.

## What the production start resolved to (qwen27b-tp3-long-q8, installed release, shipped power)

- Host tier: 98.00 GiB, 131,072 entries, 2,097,152 tokens of context (the whole possible working set; there is no cap). VRAM pool 940,672
  tokens (11.89 GiB per rank). Host pool 10,347 MiB. The engine log shows `kv-cache-method overlap` and `prefix-cache-early-publish on`.
- Power: `default` resolved to efficient: XTX pair 2,500 MHz and -125 mV, R9700 -300 MHz, -75 mV, 210 W; the stop restored stock.
- Engine E lines: 0 in the production start and in both checks below. Swap: 2,208 MiB of other programs' idle memory was swapped out
  during the start (cache pages were high when it pinned; MemAvailable was 183 GiB); no failure.

## Early publication, on against off (one quick check each, same installed release, only that key differs)

Four requests with the same 24,512-token head and different tails, one every 3 s so later ones arrive while the first is prefilling,
128-token replies at temperature 0, then the same four again, with a decode stream beside them.

| Request (sent at) | off: cached / computed tokens, first token | on: cached / computed tokens, first token |
|---|---|---|
| 1 (0 s) | 0 / 24,512, 17.5 s | 0 / 24,512, 17.5 s |
| 2 (3 s) | 0 / 24,512, 29.0 s | 4,096 / 20,416, 36.0 s |
| 3 (6 s) | 0 / 24,512, 40.2 s | 8,192 / 16,320, 28.6 s |
| 4 (9 s) | 0 / 24,512, 43.6 s | 12,288 / 12,224, 16.0 s |

Computed tokens for the four: 98,048 off, 73,472 on (25% fewer). The repeat round (same four again) is identical in both: 20,480
cached, 4,032 computed. Early publication counters after the on run: 1,628 entries published early, 3 admissions, 24,576 tokens
adopted. Decode gaps beside the staggered arrivals: p50 29.7 ms on against 30.6 ms off; p99 1.11 s on against 1.14 s off (steps that
share the card with a prefill). Request 2 was slower with it on (36.0 against 29.0 s), request 4 much faster; with four requests
this is a smoke check, not a distribution.

## Reply comparison (added after the check)

The replies of the two arms were compared afterwards: 5 of 8 identical, 3 different (staggered request 0, where both arms cached nothing, first
differing token 12; repeat requests 0 and 2 at equal cached counts, first differing tokens 5 and 61). To tell whether early publication is
the cause, the same four requests were run twice on the live server (early publication on in both, prefix cache reset between). That on-on
baseline also differs at equal cached counts: 4 of 8 pairs (staggered 0 at token 12, staggered 1 at 44, repeat 0 at 5, repeat 3 at 93), and
the first differing tokens recur (12, 5). Where the on and off arms cached different amounts (staggered 1 to 3), their replies were identical.
So run-to-run variation under concurrent batching at temperature 0 exists with early publication on against on. That does not establish
that every on-against-off difference has that cause: no isolated early-publication effect on replies was established, in either direction. The live runs overlapped other traffic (3 to 4 requests running), so their cached
counts are not comparable for the reuse benefit. The shipped key stays on. What varies the replies under concurrency is not isolated here.

## Not established

Early publication ran on a card only in this check; the soak and the speed comparison ran without it. The 98 GiB tier is larger than
anything run to completion (61,440 MiB). The decode p99 tail (+6 ms) is not explained (counters are in the experimental rad0086).
Admission is on MemAvailable, not free memory.
