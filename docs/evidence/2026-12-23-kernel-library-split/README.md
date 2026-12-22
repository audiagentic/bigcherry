# Override kernel libraries split by card (KSR05)

`libr4d-bc` builds for gfx1201 only. `libr3d-bc` builds the gfx1100 IQR GEMM rows from the same sources, which live in `components/kernel-shared/iqr/`. The gfx1201 IQ8R spill fix is a `libr4d-bc` row instead of lines in `rad0112`.

## Kernel resource records

Read from the built code objects against the previous build: VGPR and SGPR counts and spills, private and group segment sizes, largest workgroup.

| Compared | Kernels | Missing | Record differs |
|---|---|---|---|
| old `libr4d-bc` gfx1100 against new `libr3d-bc` | 3382 | 0 | 0 |
| old `libr3d-bc` against new (rows it already had) | 4836 | 0 | 0 |
| old against new `libr4d-bc` gfx1201 | 3607 | 0 | 0 |
| new int8 kernels of `libr4d-bc` against the timed spill-fix build | 351 | 0 | 0 |

The disassembly agrees: the 3382 gfx1100 kernels that moved to `libr3d-bc` and the 3607 gfx1201 kernels that stayed in `libr4d-bc` have the same instructions as before, kernel by kernel. Output of the moved rows is therefore unchanged.

## Kernel choice

`rad-kbench --graph` per rank, each on a card of the rank's type, with the old and the new libraries: every shipped config and the served local ones. A private build of the tool passed the config's head ownership and wire setting. The kernel was compared at every value of each op's ranged count, both domains.

| Covered | |
|---|---|
| Configs | 29 (every shipped one and the served local ones) |
| Rank declarations | 55 |
| (op, row count, domain) points compared | 583,824 |
| gfx1100 IQR ops moved to `libr3d-bc` | 1,776 |
| gfx1201 IQ8R ops moved to `libr4d-bc` | 12,798 |
| Any other difference | 0 |

NemoChonk's three-rank layout is newer than the build the others were compared against, so it was compared against an installed build that has it, with both override libraries built from that build's source. No rank used peer-to-peer. The local `qwen27b-long` config names neither override library, so it is unaffected.

Only two moves appear:

- gfx1100 IQR ops: `libr4d-bc` to `libr3d-bc`, same row name.
- gfx1201 IQ8R `gemm_nt_q` up to 64 rows: `libr4d` `gemm_iq8r_nt_m16` to `libr4d-bc` `gemm_iq8r_nt_m16_bc`.

Where an op's range ends at 64 rows the graph now prints one band instead of three: `libr4d` no longer wins any part of it, so its cuts at 8 and 32 no longer apply. The kernel at every row count is as listed above.

Helper ranks do not declare a graph. A gfx1100 helper loads `libr3d-bc` and `libr3d` (`archs.yaml`), never `libr4d-bc`, so it loses no row.

## Timing

No new timing: resource records and choices are unchanged apart from the two moves, and the IQ8R kernels match the records of the build timed in [the spill fix evidence](../2026-12-22-iq8r-kpar-spill-gfx1201/README.md).

## Shim

The gfx1100 build of `bc_iqr_gemm*.hip` includes `shim/bc_gfx11_i8.h`, as it did in `libr4d-bc`. It now does so in `libr3d-bc`. Converting it is in GLM11.
