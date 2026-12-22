# kernel-shared

Source that more than one kernel library compiles, each for its own card. It builds no library of its own and holds no policy and no model names
(docs/reference/engines/radiance/KERNEL_LIBRARIES.md, rules 2 and 6). Every file is listed in `engine.toml` `repo-inputs`.

- `iqr/`: the owned IQR GEMM rows (`iqr.cmake`: `bc_add_iqr_rows(target)`), built by libr4d-bc (gfx1201) and libr3d-bc (gfx1100). Its units are tracked
  in `../libr4d-bc/origins.toml`. The gfx1100 path still includes `shim/bc_gfx11_i8.h` (GLM11).
