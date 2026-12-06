# Kernel sweep rows behind the kernel catalogue (2026-12-06 AEDT)

One TSV per card architecture, model container and library arm: every row of a `rad-kbench` sweep's Speed table (op, library,
selected kernel row, geometry, device microseconds for one call). Arms: `r3`, `r3d`, `r3dbc` on gfx1100 (libr3, libr3d, and
libr3d-bc ahead of libr3d), `r4d`, `r4dbc` on gfx1201. Models: the 27B IQ8R with its two FFN shard widths, and Qwen3.6-35B-A3B
IQ8R. The catalogue (`docs/reference/engines/radiance/KERNEL_CATALOG.md`) links each row to these files and compares arms by
the summed time over the geometries of a row-count band. They are kernel-level times on one card each, not engine results.
