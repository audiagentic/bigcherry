# libr2: radiance's device kernels for RDNA2 (gfx10.3, the RX 6000 series), built from libr4d's own sources.
#
# The same method as libr3: libr4d's units are compiled through the compatibility layer r3_compat.h, which is shared. What is
# RDNA2's own is the 16x16x16 tile (r3_mma16.h, in ../libr2d-bc: gfx10.3 has no WMMA) and the list of units it builds (units.txt: the ones the remote-MoE
# helper needs; the units that use integer WMMA or attention do not build for gfx10.3 yet). libr4d's row table is compiled in unchanged
# and rows whose unit is left out are dropped at load (r2_registry.cpp).
#
# Nothing of libr4d is copied into this repository: the sources are read from RADIANCE_SRC at the commit libr2 is built against.
#
#   cmake -S engines/radiance/components/libr2 -B <build> -G Ninja -DCMAKE_PREFIX_PATH=<installed radiance> \
#         -DRADIANCE_SRC=<radiance source tree> [-DR2_TARGETS=gfx1030]
cmake_minimum_required(VERSION 3.21)
project(libr2 LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(R2_TARGETS "gfx1030" CACHE STRING "GPU targets libr2 is compiled for")
option(R2_EXPERIMENTAL_I8 "Build unqualified signed INT8 native MoE rows (gfx1030 only)" ON)
option(R2_I8_TILE_REUSE_B "Experimental INT8 tile: reuse lane-local B fragment" OFF)
if(NOT R2_EXPERIMENTAL_I8)
  message(FATAL_ERROR "libr2: signed INT8 rows are declared for gfx1030 and cannot be disabled; qualification remains unqualified")
endif()
if(R2_I8_TILE_REUSE_B AND NOT R2_EXPERIMENTAL_I8)
  message(FATAL_ERROR "R2_I8_TILE_REUSE_B requires R2_EXPERIMENTAL_I8")
endif()
if(R2_EXPERIMENTAL_I8 AND NOT R2_TARGETS STREQUAL "gfx1030")
  message(FATAL_ERROR "R2_EXPERIMENTAL_I8 requires exactly gfx1030")
endif()
set(RADIANCE_SRC "" CACHE PATH "radiance source tree (libr4d is read from it)")
if(NOT EXISTS "${RADIANCE_SRC}/libr4d/CMakeLists.txt")
  message(FATAL_ERROR "libr2: -DRADIANCE_SRC must name a radiance source tree (no ${RADIANCE_SRC}/libr4d)")
endif()
set(SHIM ${CMAKE_CURRENT_SOURCE_DIR}/../../shim)
# The gfx10.3 tile (r3_mma16.h), the int8 tile (r2_i8_tile.h) and the owned many-row W4 kernel (r2_w4_rows.*) are libr2d-bc's: libr2 reads them from there until libr2 is deleted (RUM32 D2-4).
set(R2_TILE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libr2d-bc)

# libr4d's sources, copied into the build tree with rewrites.txt applied (the shared rewriter; r3_compat.h is in ../../shim).
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(r4d ${CMAKE_CURRENT_BINARY_DIR}/r4d-src)
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../rewrite/r3_rewrite.py --source ${RADIANCE_SRC}/libr4d --out ${r4d}
          --rules ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt --native ${CMAKE_CURRENT_SOURCE_DIR}/native
  RESULT_VARIABLE rewrite_rc OUTPUT_VARIABLE rewrite_out ERROR_VARIABLE rewrite_err)
message(STATUS "libr2: ${rewrite_out}")
if(NOT rewrite_rc EQUAL 0)
  message(FATAL_ERROR "libr2: r3_rewrite.py failed: ${rewrite_err}")
endif()
# Regenerate the copied sources when any rewriter input changes, including added or removed files.
file(GLOB native_rules CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/native/*.rw)
file(GLOB r4d_inputs CONFIGURE_DEPENDS ${RADIANCE_SRC}/libr4d/*.hip ${RADIANCE_SRC}/libr4d/*.h ${RADIANCE_SRC}/libr4d/*.cpp
     ${RADIANCE_SRC}/libr4d/*.inc ${RADIANCE_SRC}/libr4d/CMakeLists.txt)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/../../rewrite/r3_rewrite.py ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt ${CMAKE_CURRENT_SOURCE_DIR}/units.txt
  ${native_rules} ${r4d_inputs})

# The unit list and each unit's flags are libr4d's own, read from its build file: `"unit|flags"`. libr2 builds the units in units.txt.
include(${SHIM}/r3_groups.cmake)
r3_read_unit_lines("${RADIANCE_SRC}" unit_lines)
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/units.txt wanted REGEX "^r4d_")
set(device "")
set(built "")
foreach(line ${unit_lines})
  r3_unit_fields("${line}" unit flags)
  if(NOT unit IN_LIST wanted)
    continue()
  endif()
  set(wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/${unit}.hip)
  # Relative to the wrapper (units/ beside r4d-src/) so its bytes do not depend on where the build tree lives.
  file(GENERATE OUTPUT ${wrapper} CONTENT "#include \"r3_compat.h\"\n#include \"../r4d-src/${unit}.hip\"\n")
  if(flags)
    set_source_files_properties(${wrapper} PROPERTIES COMPILE_OPTIONS "${flags}")
  endif()
  list(APPEND device ${wrapper})
  list(APPEND built ${unit})
endforeach()
foreach(unit ${wanted})
  if(NOT unit IN_LIST built)
    message(FATAL_ERROR "libr2: units.txt names ${unit}, which libr4d at this revision does not build")
  endif()
endforeach()
list(LENGTH built n_built)
message(STATUS "libr2: ${n_built} unit(s) built for ${R2_TARGETS}")

set(R3_DECLARE_GGML ON)
include(${SHIM}/r4d_declaration.cmake)
# libr4d's registry exports become r4d_up_*; libr2's own (r2_registry.cpp) take their place
# Keep libr4d's gfx12-only open hook private to the upstream registry.
set_source_files_properties(${r4d}/r4d_rows.cpp PROPERTIES COMPILE_DEFINITIONS
  "rad_plugin_open=r4d_up_plugin_open;rad_plugin_info=r4d_up_plugin_info;rad_kernel_schema_count=r4d_up_kernel_schema_count;rad_kernel_schema_at=r4d_up_kernel_schema_at;rad_kernel_count=r4d_up_kernel_count;rad_kernel_at=r4d_up_kernel_at;rad_kernel_concurrent=r4d_up_kernel_concurrent;rad_kernel_collective=r4d_up_kernel_collective;rad_kernel_chain=r4d_up_kernel_chain")

# r3_mma16.h is looked up with <> on ${R2_TILE_DIR} (libr2d-bc's directory), so its tile replaces libr3's WMMA one; r3_compat.h itself is the shared one in ../../shim.
rad_add_plugin(libr2 kernels
  SOURCES     ${declaration} ${CMAKE_CURRENT_SOURCE_DIR}/r2_registry.cpp ${R2_TILE_DIR}/r2_w4_rows_contract.cpp
  HIP_SOURCES ${device} ${R2_TILE_DIR}/r2_w4_rows.hip
  GPU_TARGETS ${R2_TARGETS}
  INCLUDES    ${r4d} ${CMAKE_CURRENT_SOURCE_DIR} ${R2_TILE_DIR} ${SHIM} ${RADIANCE_SRC}/kernelcommon)
target_compile_definitions(libr2 PRIVATE R2_TARGETS="${R2_TARGETS}")
if(r4d_have_ggml)
  target_compile_definitions(libr2 PRIVATE R4D_HAVE_GGML=1)
  target_include_directories(libr2 PRIVATE ${RADIANCE_SRC}/libquant)
endif()
if(R2_EXPERIMENTAL_I8)
  target_compile_definitions(libr2 PRIVATE R2_EXPERIMENTAL_I8=1)
  target_compile_options(libr2 PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-mno-wavefrontsize64>)
  add_executable(r2_i8_tile_test EXCLUDE_FROM_ALL ${R2_TILE_DIR}/r2_i8_tile_test.hip)
  target_include_directories(r2_i8_tile_test PRIVATE ${R2_TILE_DIR} ${SHIM})
  target_compile_definitions(r2_i8_tile_test PRIVATE R2_EXPERIMENTAL_I8=1)
  target_compile_options(r2_i8_tile_test PRIVATE -mno-wavefrontsize64)
  set_target_properties(r2_i8_tile_test PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "gfx1030")
  if(R2_I8_TILE_REUSE_B)
    target_compile_definitions(libr2 PRIVATE R2_I8_TILE_REUSE_B=1)
    target_compile_definitions(r2_i8_tile_test PRIVATE R2_I8_TILE_REUSE_B=1)
  endif()
endif()
# the wrappers' -cuid from their path in the build tree, so a new build directory does not miss the compiler cache
include(${SHIM}/r3_cuid.cmake)
r3_build_tree_cuid(libr2 ${device})
# libr4d builds its device code at C++17 (its own build file says why); the same here
set_target_properties(libr2 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
target_link_libraries(libr2 PRIVATE ${CMAKE_DL_LIBS})

# Stubs for the entry points of the units left out, made from what the objects leave undefined (the shared generator in ../../shim).
find_program(R2_NM nm REQUIRED)
set(stub_src ${CMAKE_CURRENT_BINARY_DIR}/r3_stubs.S)
set(stub_obj ${CMAKE_CURRENT_BINARY_DIR}/r3_stubs.o)
add_custom_command(TARGET libr2 PRE_LINK
  COMMAND ${Python3_EXECUTABLE} ${SHIM}/r3_gen_stubs.py ${R2_NM} ${stub_src} $<TARGET_OBJECTS:libr2> ${r4d_simd_objects}
  COMMAND ${CMAKE_CXX_COMPILER} -c ${stub_src} -o ${stub_obj}
  COMMAND_EXPAND_LISTS VERBATIM)
target_link_options(libr2 PRIVATE ${stub_obj})
set_property(TARGET libr2 APPEND PROPERTY LINK_DEPENDS ${SHIM}/r3_gen_stubs.py)

target_include_directories(libr2 PRIVATE ${RADIANCE_SRC}/abi)

# The W4NL64 rows row's host contract. Card-free.
include(CTest)
if(BUILD_TESTING)
  add_executable(r2_w4_rows_contract_test EXCLUDE_FROM_ALL
    ${R2_TILE_DIR}/r2_w4_rows_contract.cpp
    ${R2_TILE_DIR}/r2_w4_rows_test.cpp)
  target_include_directories(r2_w4_rows_contract_test PRIVATE ${R2_TILE_DIR} ${RADIANCE_SRC}/abi)
  set_target_properties(r2_w4_rows_contract_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  # Keep the design's CTest filter and the component runner's target/name equality.
  add_custom_target(r2_w4_rows_contract DEPENDS r2_w4_rows_contract_test)
  add_test(NAME r2_w4_rows_contract COMMAND r2_w4_rows_contract_test)
endif()

# Registry capability preservation, including missing/duplicate/stub refusal.
if(BUILD_TESTING)
  add_executable(r2_registry_test EXCLUDE_FROM_ALL r2_registry.cpp r2_registry_test.cpp)
  target_include_directories(r2_registry_test PRIVATE ${R2_TILE_DIR} ${RADIANCE_SRC}/abi)
  target_compile_definitions(r2_registry_test PRIVATE R2_TARGETS="gfx1030")
  target_compile_options(r2_registry_test PRIVATE -UNDEBUG)
  set_target_properties(r2_registry_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r2_registry_test COMMAND r2_registry_test valid)
  foreach(case missing duplicate stub)
    add_custom_target(r2_registry_${case} DEPENDS r2_registry_test)
    add_test(NAME r2_registry_${case} COMMAND r2_registry_test ${case})
  endforeach()
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/../libgeneric-gfx11/bc_generic.cmake)
bc_add_generic(libr2_generic "${R2_TARGETS}")
