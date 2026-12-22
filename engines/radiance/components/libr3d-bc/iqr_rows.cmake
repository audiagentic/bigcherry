# The owned IQR GEMM rows on gfx1100, compiled from libr4d-bc's sources (one table and one unit, two libraries: libr4d-bc builds them for gfx1201).
set(bc_iqr ${CMAKE_CURRENT_SOURCE_DIR}/../libr4d-bc)
target_sources(libr3d-bc PRIVATE ${bc_iqr}/iqr_rows.cpp ${bc_iqr}/bc_8a8_host.cpp
  ${bc_iqr}/bc_iqr_gemm.hip ${bc_iqr}/bc_iqr_gemm_p1.hip ${bc_iqr}/bc_iqr_gemm_p2.hip ${bc_iqr}/bc_iqr_gemm_p3.hip)
target_include_directories(libr3d-bc PRIVATE ${bc_iqr})
