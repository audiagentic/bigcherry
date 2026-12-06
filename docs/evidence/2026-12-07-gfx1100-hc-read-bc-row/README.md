# hc_read_e4m3_bc on gfx1100 (RUM39), 2026-12-07

`rad-kbench` (bump-2.5.0 build), one 7900 XTX, Qwen4 IQ4R container, `--bench`, `--op hc_read`. Arms: `libbciqr:libr3:libr3_generic:libref`
(base) and `libr3d-bc:libbciqr:libr3:libr3_generic:libref` (the new row first). libr3d-bc built against the radiance source tree of the
installed 2.5.0 engine with `<work-root>` toolchains; the table is in `docs/planning/active/patching-radiance-upstream/RUM39.md`
("Measured"). 30 of 30 correctness cases pass (worst rel_l2 1.277e-2).

Built code object (card-free): `hc_read_fused_kernel` 64 instances at 245 VGPRs and `hc_read_a_kernel` at 243, no spill; the same kernels in libr3
spill 119 to 137 dwords under upstream's `amdgpu_waves_per_eu(9, 9)`. `hc_up_w_kernel` still spills 66 dwords at 256 VGPRs.

Not measured here: engine decode (the kernel gain is 8 to 11 us on two of three small-row shapes, at most about 1 to 1.5 ms of a decode step).
