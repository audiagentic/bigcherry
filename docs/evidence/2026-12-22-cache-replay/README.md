# Cache method replay (not part of the build)

Written 22 December 2026 on Radiance 2.12, kept from branch `node/cache-replay`. "This folder's component" below is `engines/radiance/components/kv-cache`.

Card-free comparison of host KV tier cache methods. Handover state; nothing here is built by CI.

## Files

| File | What |
|---|---|
| `replay_two_methods.cpp` | `tests/carousel.cpp` with four traffic shapes and the last-N-whole score; `copy-all` and `overlap` |
| `table_two_methods.csv` | its results. `refused_pass=0` rows need `trim_sparing`'s second pass switched off by `BC_NO_REFUSED` |
| `replay_keep_recent.cpp`, `table_keep_recent.csv` | the same with `keep-recent:4` and `:8`; needs the diff below |
| `wip-keep-recent.diff` | unfinished method and ordering hook, against the composed 2.12 source (`src/core`) and this folder's component |
| `sim.py`, `sens.py` | set model of the same schedules: no engine, entries kept once, capacity 0.75 V + H |

## Run

1. Compose the pinned 2.12 source with the production patches into a folder.
2. Copy one of the `.cpp` files over `components/kv-cache/tests/carousel.cpp`.
3. Configure a CPU build (`-DRAD_WITH_HIP=OFF`, with `-DBC_KV_CACHE_CMAKE` and the other component CMake files) and
   build `bc_kv_cache_carousel`. It prints the CSV. Under a minute to run.
4. The set model: `python3 sim.py [snapshot-blocks] [loan-share]`; `python3 sens.py` reads `table.csv` beside it.

## Known state

- The set model meets last-3 = 0 with "newest K, then returned, then the rest (longest first)".
- `keep-recent` in the real tier code does NOT: with one-offs between a long chat's turns it still loses blocks in
  15-85 % of checks at host sizes up to 1x. It ranks only host-side victims and admission and leaves the VRAM eviction
  list as it was. The cause is not yet found.
- `copy-all` and `overlap` trace results are the same as on the unchanged base with the diff applied.
- Not modelled: copy time, parallel requests, expert loans (set model only), real snapshot spacing, recorded traffic.
- "Lost a block" counts a trimmed tail as well as a lost start.
