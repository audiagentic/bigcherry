# RSC67 card-free KV trace replay

The exact fixtures record real cache operations with the version 1 Recorder, then replay them through the same cache rig as the carousel. A fixture requires both host offloads and restores. The small beside-step budget uses 128-token prefill steps and allows a four-entry ordinary copy batch with the recorded 256-entry limit for flushes.

| Fixture | Reused tokens | Host offloads | Restores | Copy waits |
| --- | ---: | ---: | ---: | ---: |
| Copy-all, beside 256 | 6,592 | 113 | 412 | 0 |
| Overlap, beside 256 | 6,592 | 113 | 412 | 0 |
| Overlap, beside 4 | 6,592 | 113 | 412 | 2 |

Each row matches the corresponding Recorder input workload exactly. The stateful fixture resumes at a 32-token snapshot below the 80-token attention hit and recomputes the state when snapshots are disabled. The concurrent fixture checks all four releases, shared prompt blocks and a preempted admission. Reader fixtures cover old headers, a trace stopped by its size limit, a dropped event and an unknown version.

The 512/512 carousel workload and the 1024/1024 Zipf workload matched the existing carousel byte-for-byte after masking only the measured wall and per-tick timing values. A deterministic 100,000-request trace replayed on one CPU in 3.254 seconds with zero requests left unfinished. That run measures replay cost on synthetic traffic.

The `kv-trace` experiment compiled against the pinned stock source. RSC67 step 3 is the first real 27B trace and the 5% recorded-versus-replayed reuse comparison.

Raw fixture, carousel and scale results are in `artifacts/RSC67`.

## First on-card trace

Both starts used the same recorder-enabled build
`393e77c2c53cf215497356c58639df15`, stock power and the 27B TP3 production
layout with Q27C's overlap, 524,288 stated cache and context limits, and
resumable checkpoint calibration. Measured capacity was 524,304 device
tokens, 786,464 host tokens and 260 snapshots in both arms. The sequence
was Q27C's 58 requests, one- and eight-client decode, then a cold
210,862-token known-answer prompt. Both starts shut down cleanly.

| Measurement | Recording off | Recording on |
| --- | ---: | ---: |
| Correct Q27C answers | 58/58 | 58/58 |
| Q27C cache reuse, tokens | 455,616 | 455,616 |
| Q27C cache waits | 0 | 0 |
| Median Q27C fill first-token time | 16.176 s | 16.179 s |
| Decode time per engine step | 24.67 ms | 24.67 ms |
| Eight-client decode throughput | 889.53 tok/s | 889.11 tok/s |
| Cold 210,862-token first-token time | 119.110 s | 119.587 s |

The long-prompt answers were correct in both runs. Its first-token time
differed by 0.477 seconds (0.40%) in this single pair.

### Recorded-method replay

The trace has 73 arrivals, admissions, first tokens and releases, with no
dropped events or size-limit stop. With the 27B's remaining-prefill
governor order, the replay finished all 73 and reproduced 455,616 recorded
resume tokens exactly. Every request's reuse matched, so there were no
nonzero differences to list. The predicted first-token steps were up to
nine steps early and zero steps late. The cache result uses fixed recorded
admissions and represents a reuse proof for this workload.

The initial arrival-order replay matched the resume total, but left the
short startup canary unfinished. Its long concurrent prompt took the
step budget when the replay walked requests by arrival. The corrected
replay calls the engine governor's key with each request's current
prompt remainder. The regression reproduces both orders. Recorded
first-token steps now serve as a comparison against computed prompt
completion.

For this trace, supply the effective prefill governor from the layout.

```sh
bc_kv_cache_replay TRACE \
  --prefill-governor 'kind=budget;factor=1.5;long_tokens=16384;order=remaining;age_ms=120000'
```

The timing logs, raw numeric trace and both replay reports are in
`artifacts/RSC67/step3` under the host work root. Recording in production
requires the owner's separate approval.
