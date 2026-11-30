# RSC26: host KV tier on Radiance 2.4.1 - restore, hang load, start-up, prefill cost and pinned memory

2026-12-01, 02:56-04:00 AEDT, `gpu` leases. `qwen27b-tp3-long-q8` (7900 XTX pair and R9700), efficient power, the stock
lane built with `--experiment tier-offload` (rad0076, rad0078-rad0081) from this change, build plan `f3ba3f13`.
`host-kv-mib: auto`, `kv-tier-verify: sample`, set in a copy of the config; no shipped config turns the tier on.

## Restore, tier on and off (same build, one run each)

Pool shrunk (`max-model-len: 114688`, `gpu-headroom-mib: 10240`, `prefix-cache-ttl: 0`): a 56.7K-token conversation is
pushed out of VRAM by two ~97K-token prompts and resumed. Auto chose 43,904 MiB (the whole working set).

| | Tier on | Tier off |
|---|---|---|
| Returning turn | 2.86 s | 27.18 s |
| Tokens reused | 60,416 (as from VRAM) | 0 |
| Resume from VRAM, before the push | 2.26 s | 1.98 s |
| Sampled checks / failed | 708 / 0 | - |

The reply ids matched the VRAM-resumed reply in both arms, the cold one included, so they do not tell the arms apart.
The tier's VRAM staging took 2.3% of each rank's pool (114,464 against 117,152 tokens).

## Load that used to hang

One decode stream beside back-to-back ~130K-token prompts at 262,144 context, auto at 100,352 MiB: survived 601 s, 8
long prompts, no stall (`hang-load.txt`).

## Cold prefill, on-off-off-on (`cold.py.txt`, `timing.log.txt`)

Shrunk pool, prefix cache emptied before each prompt. Means on / off: 61K tokens 26.91 / 26.90 s, 77K 34.90 / 35.12 s,
72K 32.46 / 32.30 s. No measurable cost; run-to-run drift was about 0.9 s.

## Start-up at 262,144 context

Ready in 22.1 s with the tier off and 33.1 s with auto (98 GiB). The earlier hang-load start with the same tier took
about 9 minutes: the model was read in 13 s, then one thread ran without logging for about 8.5 minutes. It did not
recur (one of two starts at that size); its cause is not known.

## Pinned memory (`pinbench.cpp.txt`, `pinbench.log.txt`)

- 98 GiB of pinned host memory left every card's `mem_info_gtt_used` at 0; drm fdinfo charged it as CPU-domain memory.
  `ttm.pages_limit` (94.27 GiB here) does not bound it. The bound is amdgpu's cap on pinned memory (RAM less 1/64 and
  1.5 GiB), which bc-serve's host ledger already plans against. While serving at 98 GiB, GTT use was also 0.
- Allocation took 8.6 s as one range (three runs), in 4 GiB pieces or in 1 GiB pieces; freeing took 0.2 s.
- Copy rate, GiB/s to host / to VRAM, with 12,544 KiB pieces, the same alone and with all cards at once: 7900 XTX
  13.2 / 12.4 each, R9700 (PCIe 4.0 x4) 6.4 / 6.3, 6900 XT 3.3 / 3.3. With 196 KiB pieces: 9.0 / 8.4, 5.7 / 5.4,
  3.0 / 2.9.

## Not shown

Restore and start-up are single runs. One layout; none with a gfx1030 card serving (RSC28). The cost of the gather
kernels and the tier at a full host arena were not measured. `host-kv-mib: auto` sizes for a tier that copies
everything it publishes; that policy is being redesigned, so it stays opt-in.
