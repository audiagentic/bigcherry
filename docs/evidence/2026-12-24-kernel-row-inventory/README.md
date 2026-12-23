# Which kernel rows do our layouts use? (24 December 2026)

`inventory.tsv` lists every row of `libr3d-bc`, `libr4d-bc` and `libr2d-bc`, and the split-cache rows our patch rad0056 adds to upstream's
`libr4d`. For each it gives the number of shipped, candidate and local layouts that select it, and a verdict. Plan: KSR11.

## How it was made

- Row names: read from the libraries of a build of 2026-12-24 with all cards hidden.
- Selection: saved graph declarations. For the RX 7900 XTX, 42 layout and rank pairs from the check of #3624. For the R9700, listings
  made on 23 December of one layout for each model, card count and cache type. Flash-Next layouts that differ only in helpers share one.
- A layout counts once, whatever its number of ranks.

## Limits

- A helper process declares no graph. Its rows are kept from the known helper operations, not from a listing.
- `libr3moe` does not load outside the engine, so its rows are not listed. It carries the expert hand-off and holds no candidates.
- Kernel variants inside a used row are not covered. KSR09 found about 6,300 of them for weight formats no layout has.
- The R9700 listings predate Radiance 2.12.1. The rows to move or delete are listed again on the current build before the change.
