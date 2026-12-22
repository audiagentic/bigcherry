# Kernel row inventory, 2026-12-22 (AEDT)

`inventory.tsv`: every row of `libr3d-bc`, `libr4d-bc`, `libr2d-bc` and `libgeneric_gfx11` as loaded card-free from the installed
Radiance 2.110.12.0 release, with the upstream libraries that have a row of the same name, where it was seen selected, and the
first verdict. Plan: KSR05.

Limits: "not seen" is not "unused". Selection comes from the libr3d-bc shipped-graph fixture (rank 0, gfx1100, old libr3 row
names) and four saved `/graph` exports; no gfx1201 or gfx1030 rank, helper process or Flash-Next 4-card config is covered.
`moe-remote`'s rows are not listed (`libr3moe` does not load outside the engine). The verdicts are a triage, not decisions: a row
is decided by KSR05's rules.
