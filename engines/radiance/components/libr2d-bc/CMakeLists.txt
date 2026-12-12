# libr2d-bc: BigCherry's gfx1030 library. libr4d-bc's one row (the rotated FP8 activation quantiser) and the routed-expert GEMM rows (extra_rows.cpp:
# W4, E4M3 and int8 experts, and the owned many-row W4 kernel r2_w4_rows.hip), each over upstream's unit read from RADIANCE_SRC as it stands. The
# units reach gfx10.3 through the shared compatibility header (../../shim), included ahead of them by the compiler (the units are not edited, no
# build-time rewrite), with the owned tiles in this directory: r3_mma16.h (16x16x16), r2_i8_tile.h (int8 dot4).
cmake_minimum_required(VERSION 3.21)
project(libr2d_bc LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree (libr4d is read from it)")
if(NOT EXISTS "${RADIANCE_SRC}/libr4d/r4d_quant_act_fp8.hip")
  message(FATAL_ERROR "libr2d-bc: -DRADIANCE_SRC must name a radiance source tree")
endif()
set(r4d ${RADIANCE_SRC}/libr4d)
set(shared ${CMAKE_CURRENT_SOURCE_DIR}/../libr4d-bc)
set(tile ${CMAKE_CURRENT_SOURCE_DIR})   # r3_mma16.h: the gfx10.3 tile, this component's own
set(compat ${CMAKE_CURRENT_SOURCE_DIR}/../../shim)   # r3_compat.h

set_source_files_properties(${shared}/had_quant_act_fp8.hip PROPERTIES COMPILE_OPTIONS "-include;r3_compat.h")
# libr4d's grouped routed-expert unit, with its own flags from libr4d's build file (the shared reader of the shim).
include(${compat}/r3_groups.cmake)
r3_read_unit_lines("${RADIANCE_SRC}" unit_lines)
set(moe_flags "")
foreach(line ${unit_lines})
  r3_unit_fields("${line}" unit flags)
  if(unit STREQUAL "r4d_moe")
    set(moe_flags "${flags}")
    set(moe_found ON)
  endif()
endforeach()
if(NOT moe_found)
  message(FATAL_ERROR "libr2d-bc: libr4d at this revision does not build r4d_moe")
endif()
set(moe_unit ${CMAKE_CURRENT_BINARY_DIR}/units/moe_unit.hip)
file(GENERATE OUTPUT ${moe_unit} CONTENT "#include <r4d_moe.hip>\n")
set_source_files_properties(${moe_unit} PROPERTIES COMPILE_OPTIONS "-include;r3_compat.h;${moe_flags}")
# The host side of the unit's rows: libr4d's own layout hooks and operand shapes, compiled from RADIANCE_SRC (its CPU SIMD dispatch objects with them).
include(${RADIANCE_SRC}/cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r4d_hsimd ${r4d}/r4d_hsimd_kernels.cpp r4d_simd_objects DEFINE R4D_HSIMD_LEVEL INCLUDES ${r4d})
rad_add_plugin(libr2d-bc kernels
  SOURCES     ${shared}/registry.cpp ${shared}/shapes.cpp ${CMAKE_CURRENT_SOURCE_DIR}/extra_rows.cpp ${CMAKE_CURRENT_SOURCE_DIR}/r2_w4_rows_contract.cpp
              ${r4d}/r4d_layout.cpp ${r4d}/r4d_fp8_layout.cpp ${r4d}/r4d_iqr_layout.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../libr3d-bc/r4d_cfg.cpp ${r4d}/r4d_hsimd.cpp ${r4d_simd_objects}
  HIP_SOURCES ${shared}/had_quant_act_fp8.hip ${moe_unit} ${CMAKE_CURRENT_SOURCE_DIR}/r2_w4_rows.hip
  GPU_TARGETS gfx1030
  INCLUDES    ${r4d} ${RADIANCE_SRC}/kernelcommon ${RADIANCE_SRC}/abi ${RADIANCE_SRC}/libquant ${shared} ${tile} ${compat})
target_compile_definitions(libr2d-bc PRIVATE R2_EXPERIMENTAL_I8=1)
target_compile_options(libr2d-bc PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-mno-wavefrontsize64>)
set_target_properties(libr2d-bc PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_compile_definitions(libr2d-bc PRIVATE BC_PLUGIN_NAME="libr2d-bc" BC_PLUGIN_ARCH="gfx1030")
target_link_libraries(libr2d-bc PRIVATE ${RAD_HIP_RUNTIME})
target_link_options(libr2d-bc PRIVATE "LINKER:--no-undefined")
# RUM32: BigCherry's gfx1030 library, listed ahead of libr2 in a helper's libraries while libr2 serves the rows not moved yet (D2-4 deletes it). The
# rows and sources are libr4d-bc's (../libr4d-bc) and this directory's; only the card and the compatibility layer differ.
