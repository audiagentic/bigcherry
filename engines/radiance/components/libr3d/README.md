# libr3d

Upstream's RDNA3 kernel library, built from the selected engine source with nothing of ours in it. The stock engine build
targets gfx1201 only, and `libr3d/CMakeLists.txt` skips itself on any build that has no gfx11 target, so the stock
release has no libr3d. This component builds that same directory for gfx1100 and installs `kernels/libr3d.so`, which the
release bundle takes into its verified membership with every other kernel library.

It exists so that a configuration can list `libr3d` ahead of `libr3` and the release proves the upstream rows that would
replace libr3's (RUM34). Nothing selects it by default: a library no `kernels:` list names is not loaded.
