# libr2d-bc: BigCherry's gfx1030 library. libr4d-bc's one row (the rotated FP8 activation quantiser) and the helper's other rows (extra_rows.cpp:
# W4 and int8 experts, the gather, the gated quantiser, and the owned many-row W4 kernel r2_w4_rows.hip), each over upstream's unit read from RADIANCE_SRC as it stands. The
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
set(fused_flags "")
foreach(line ${unit_lines})
  r3_unit_fields("${line}" unit flags)
  if(unit STREQUAL "r4d_moe")
    set(moe_flags "${flags}")
    set(moe_found ON)
  elseif(unit STREQUAL "r4d_fused_quant")
    set(fused_flags "${flags}")
    set(fused_found ON)
  endif()
endforeach()
if(NOT moe_found OR NOT fused_found)
  message(FATAL_ERROR "libr2d-bc: libr4d at this revision does not build r4d_moe and r4d_fused_quant")
endif()
set(moe_unit ${CMAKE_CURRENT_BINARY_DIR}/units/moe_unit.hip)
# The unit defines the form and down-tile pins the remote-MoE helper resolves (r3_moe_worker, moe_remote_gpu.h); this library builds hidden, so the declarations ahead of
# the include give them default visibility (libr3d-bc does the same for its wrapper).
file(GENERATE OUTPUT ${moe_unit} CONTENT "extern \"C\" __attribute__((visibility(\"default\"))) void r4d_moe_gemm_pin_prefill(int);\nextern \"C\" __attribute__((visibility(\"default\"))) void r4d_moe_gemm_pin_down_tile(int);\n#include <r4d_moe.hip>\n")
set_source_files_properties(${moe_unit} PROPERTIES COMPILE_OPTIONS "-include;r3_compat.h;${moe_flags}")
set(fused_unit ${CMAKE_CURRENT_BINARY_DIR}/units/fused_unit.hip)
# The one residual rewrite of this component: upstream's fused all-reduce quantiser spells gfx12's store wait (s_wait_storecnt) in an inline asm, which gfx10.3
# rejects at compile time (it waits on the same counter with s_waitcnt_vscnt, as gfx11 does). Every occurrence is replaced in a build-tree copy,
# failing the configure if upstream's text no longer has it; the unit is otherwise upstream's. Exit: an upstream guard on the mnemonic (RUM42 list).
file(READ ${r4d}/r4d_fused_quant.hip fused_text)
string(FIND "${fused_text}" "s_wait_storecnt 0x0" fused_at)
if(fused_at EQUAL -1)
  message(FATAL_ERROR "libr2d-bc: r4d_fused_quant.hip at this revision no longer has the s_wait_storecnt literal this build replaces")
endif()
string(REPLACE "s_wait_storecnt 0x0" "s_waitcnt_vscnt null, 0x0" fused_text "${fused_text}")
# The unit's fused all-reduce forms size their flag array from r4d_ar_max_blocks(), which upstream defines in its all-reduce unit (a header with gfx12-only asm, not includable
# here); the helper never runs a collective, so only the cap is taken: its number is read from upstream's header, and the configure fails if it is not there.
file(READ ${r4d}/r4d_ar_oneshot_2rank_wht6.h ar_header)
string(REGEX MATCH "#define R4D_AR_MAX_BLOCKS ([0-9]+)" ar_match "${ar_header}")
if(NOT ar_match)
  message(FATAL_ERROR "libr2d-bc: r4d_ar_oneshot_2rank_wht6.h at this revision no longer defines R4D_AR_MAX_BLOCKS")
endif()
# Likewise r4d_ar_gather_inv, a collective's table build: it reports failure, so a launch that asked for it is refused.
file(GENERATE OUTPUT ${fused_unit} CONTENT "${fused_text}\nint r4d_ar_max_blocks(void) { return ${CMAKE_MATCH_1}; }\nint r4d_ar_gather_inv(long, long, long, long) { return -1; }\n")
set_source_files_properties(${fused_unit} PROPERTIES COMPILE_OPTIONS "-include;r3_compat.h;${fused_flags}")
# The host side of the unit's rows: libr4d's own layout hooks and operand shapes, compiled from RADIANCE_SRC (its CPU SIMD dispatch objects with them).
include(${RADIANCE_SRC}/cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r4d_hsimd ${r4d}/r4d_hsimd_kernels.cpp r4d_simd_objects DEFINE R4D_HSIMD_LEVEL INCLUDES ${r4d})
include(${CMAKE_CURRENT_SOURCE_DIR}/nck_mx.cmake)
rad_add_plugin(libr2d-bc kernels
  SOURCES     ${shared}/registry.cpp ${shared}/shapes.cpp ${CMAKE_CURRENT_SOURCE_DIR}/extra_rows.cpp ${CMAKE_CURRENT_SOURCE_DIR}/r2_w4_rows_contract.cpp
              ${r4d}/r4d_layout.cpp ${r4d}/r4d_fp8_layout.cpp ${r4d}/r4d_iqr_layout.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../libr3d-bc/r4d_cfg.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../shim/bc_helper_config.cpp ${r4d}/r4d_hsimd.cpp ${r4d_simd_objects}
  HIP_SOURCES ${nck_units} ${shared}/had_quant_act_fp8.hip ${moe_unit} ${fused_unit} ${CMAKE_CURRENT_SOURCE_DIR}/r2_w4_rows.hip
  GPU_TARGETS gfx1030
  INCLUDES    ${r4d} ${RADIANCE_SRC}/kernelcommon ${RADIANCE_SRC}/abi ${RADIANCE_SRC}/libquant ${shared} ${tile} ${compat})
target_compile_definitions(libr2d-bc PRIVATE R2_EXPERIMENTAL_I8=1)
target_compile_options(libr2d-bc PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-mno-wavefrontsize64>)
set_target_properties(libr2d-bc PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_compile_definitions(libr2d-bc PRIVATE BC_PLUGIN_NAME="libr2d-bc" BC_PLUGIN_ARCH="gfx1030")
# shim/bc_helper_config.cpp: the helper (r3_moe_worker) installs its settings through bc_r4d_configure_helper in
# every plugin the plan names, and libr4d's own units here read them through bc_r4d_helper_config. The two functions are exported by the unit's visibility pragma.
target_link_libraries(libr2d-bc PRIVATE ${RAD_HIP_RUNTIME})
target_link_options(libr2d-bc PRIVATE "LINKER:--no-undefined")
# RUM32: BigCherry's gfx1030 library, listed ahead of upstream's libr2d in a helper's libraries (libr2 was deleted in D2-4). The
# rows and sources are libr4d-bc's (../libr4d-bc) and this directory's; only the card and the compatibility layer differ.

find_package(Python3 REQUIRED COMPONENTS Interpreter)
include(CTest)
if(BUILD_TESTING)
  get_filename_component(bc_llvm_bin "${CMAKE_HIP_COMPILER}" DIRECTORY)
  get_filename_component(bc_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  add_custom_target(libr2d_bc_built_plugin_tests DEPENDS libr2d-bc)
  add_test(NAME libr2d_bc_built_plugin_tests
    COMMAND ${Python3_EXECUTABLE} -m tools.tests.release.run_libr2d_bc_built_plugin_tests test_libr2d_bc_built_schemas test_kernel_shadows test_kernel_lds_waits
    WORKING_DIRECTORY ${bc_repo_root})
  set_tests_properties(libr2d_bc_built_plugin_tests PROPERTIES ENVIRONMENT
    "PYTHONPATH=${bc_repo_root}/tools:${bc_repo_root};BC_WORK_ROOT=${CMAKE_BINARY_DIR};BC_REQUIRE_BUILT=1;BC_LIBR2D_BC_SO=$<TARGET_FILE:libr2d-bc>;BC_LDS_SO=$<TARGET_FILE:libr2d-bc>;BC_LLVM_BIN=${bc_llvm_bin};BC_SHADOW_LIBRARY=libr2d-bc;BC_SHADOW_OURS=$<TARGET_FILE:libr2d-bc>;BC_SHADOW_UPSTREAM=libr2d,libgeneric;BC_SHADOW_HOMES=${CMAKE_BINARY_DIR}/../../radiance_home,${RADIANCE_HOME}")
endif()
