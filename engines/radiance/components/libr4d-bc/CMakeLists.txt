# libr4d-bc: BigCherry's overlay on upstream libr4d, listed ahead of libr4d in --kernels, for gfx1100 and gfx1201 (RUM32; the IQR rows folded in, RUM42 step 7).
# One plugin, both architectures: every device source is built for both and the runtime picks the code object of the card a launch runs on.
#
#   cmake -S engines/radiance/components/libr4d-bc -B <build> -G Ninja -DCMAKE_PREFIX_PATH=<installed radiance> \
#         -DRADIANCE_SRC=<radiance source tree>
cmake_minimum_required(VERSION 3.21)
project(libr4d_bc LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree (the plugin ABI headers and libr4d's headers and units are read from it)")
if(NOT EXISTS "${RADIANCE_SRC}/abi" OR NOT EXISTS "${RADIANCE_SRC}/libr4d/r4d_quant_act_fp8.hip" OR NOT EXISTS "${RADIANCE_SRC}/libr4d/r4d_iqr.h")
  message(FATAL_ERROR "libr4d-bc: -DRADIANCE_SRC must name a radiance source tree (no ${RADIANCE_SRC}/abi or libr4d)")
endif()
set(r4d ${RADIANCE_SRC}/libr4d)

# The weight layout, relayout, shape and fusion hooks are host code of upstream's libr4d (r4d_iqr_layout.cpp, r4d_shapes.cpp, r4d_fuse.cpp), compiled here unchanged: the
# stored bytes are libr4d's and libr3's own, and no hook is looked up in another plugin. The layout loops run on the CPU level picked at run time (r4d_hsimd).
include("${RADIANCE_SRC}/cmake/RadSimdLevels.cmake")
rad_simd_level_objects(r4d_hsimd "${r4d}/r4d_hsimd_kernels.cpp" r4d_simd_objects
  DEFINE R4D_HSIMD_LEVEL INCLUDES "${r4d}")
rad_add_plugin(libr4d-bc kernels
  SOURCES     "${CMAKE_CURRENT_SOURCE_DIR}/registry.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/shapes.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/extra_rows.cpp"
              "${CMAKE_CURRENT_SOURCE_DIR}/bc_8a8_host.cpp" ${r4d}/r4d_iqr_layout.cpp ${r4d}/r4d_fuse.cpp ${r4d}/r4d_hsimd.cpp ${r4d_simd_objects}
  HIP_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/had_quant_act_fp8.hip"
              ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_embed.hip ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_vocab.hip
              ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_gemm.hip ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_gemm_p1.hip
              ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_gemm_p2.hip ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_gemm_p3.hip
              ${r4d}/r4d_keyed.hip
  GPU_TARGETS gfx1100 gfx1201
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR} ${r4d} ${RADIANCE_SRC}/libquant ${RADIANCE_SRC}/kernelcommon ${CMAKE_CURRENT_SOURCE_DIR}/../../shim)   # the gfx11 instruction stand-ins (bc_gfx11_i8.h)
target_include_directories(libr4d-bc PRIVATE ${RADIANCE_SRC}/abi)
# libr4d builds its device code at C++17: the owned copies of its units do the same (contraction is off for every plugin: rad_add_plugin).
set_target_properties(libr4d-bc PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
target_compile_definitions(libr4d-bc PRIVATE BC_PLUGIN_NAME="libr4d-bc" BC_PLUGIN_ARCH="gfx1100 gfx1201" BC_QUANT_CONCURRENT=1)
target_link_libraries(libr4d-bc PRIVATE ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
# The compiled upstream units define many symbols of their own (r4d_shape_*, r4d_fuse_*, r4d_hsimd_*, the included quantiser's r4d_* entry points): the plugin exports
# only the plugin ABI and what the IQR overlay exported before them (exports.map).
target_link_options(libr4d-bc PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
set_property(TARGET libr4d-bc APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")

# The built-plugin test: the row table and hook contract of the BUILT libr4d-bc.so (a declared component test, component.toml [test] targets). The lane's component-tests
# step runs it with BC_REQUIRE_BUILT=1: a missing artifact or a mismatch fails, and so does a skipped test.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
include(CTest)
if(BUILD_TESTING)
  get_filename_component(bc_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  add_custom_target(libr4d_bc_built_plugin_tests DEPENDS libr4d-bc)
  add_test(NAME libr4d_bc_built_plugin_tests
    COMMAND ${Python3_EXECUTABLE} -m tools.tests.release.run_libr4d_bc_built_plugin_tests test_libr4d_bc_built_rows
    WORKING_DIRECTORY ${bc_repo_root})
  set_tests_properties(libr4d_bc_built_plugin_tests PROPERTIES ENVIRONMENT
    "PYTHONPATH=${bc_repo_root}/tools:${bc_repo_root};BC_WORK_ROOT=${CMAKE_BINARY_DIR};BC_REQUIRE_BUILT=1;BC_LIBR4D_BC_SO=$<TARGET_FILE:libr4d-bc>")
endif()
