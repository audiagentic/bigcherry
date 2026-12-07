# libgeneric-gfx11

Upstream libgeneric, unchanged, built for gfx1100 as `libr3_generic.so` (the generic fallback behind libr3 and libr3d-bc).
Split out of libr3 (RCS29 S02) so the fallback survives libr3. libr2 reuses `bc_generic.cmake` for its gfx1030 build.
