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
