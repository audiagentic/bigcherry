# bc-iqr: BigCherry's owned IQR kernel rows for gfx1100 and gfx1201, a plugin listed ahead of libr3 and libr4d in --kernels
# (RCS23). One plugin, both architectures; its rows reuse the base library's layout hooks.
#
#   cmake -S engines/radiance/components/bc-iqr -B <build> -G Ninja -DCMAKE_PREFIX_PATH=<installed radiance> \
#         -DRADIANCE_SRC=<radiance source tree>
cmake_minimum_required(VERSION 3.21)
project(bc_iqr LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree (the plugin ABI headers and libr4d's headers are read from it)")
if(NOT EXISTS "${RADIANCE_SRC}/abi" OR NOT EXISTS "${RADIANCE_SRC}/libr4d/r4d_iqr.h")
  message(FATAL_ERROR "bc-iqr: -DRADIANCE_SRC must name a radiance source tree (no ${RADIANCE_SRC}/abi or libr4d)")
endif()

# The weight layout, relayout, shape and fusion hooks are host code of upstream's libr4d (r4d_iqr_layout.cpp, r4d_shapes.cpp,
# r4d_fuse.cpp), compiled here unchanged: the stored bytes are libr4d's and libr3's own (libr3 compiles the same files), and no
# hook is looked up in another plugin. The layout loops run on the CPU level picked at run time (r4d_hsimd).
include("${RADIANCE_SRC}/cmake/RadSimdLevels.cmake")
rad_simd_level_objects(r4d_hsimd "${RADIANCE_SRC}/libr4d/r4d_hsimd_kernels.cpp" r4d_simd_objects
  DEFINE R4D_HSIMD_LEVEL INCLUDES "${RADIANCE_SRC}/libr4d")
rad_add_plugin(libbciqr kernels
  SOURCES     ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_plugin.cpp
              ${CMAKE_CURRENT_SOURCE_DIR}/bc_8a8_host.cpp ${RADIANCE_SRC}/libr4d/r4d_iqr_layout.cpp ${RADIANCE_SRC}/libr4d/r4d_shapes.cpp ${RADIANCE_SRC}/libr4d/r4d_fuse.cpp
              ${RADIANCE_SRC}/libr4d/r4d_hsimd.cpp ${r4d_simd_objects}
  HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_embed.hip ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_vocab.hip
                ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_gemm.hip ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_gemm_p1.hip
                ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_gemm_p2.hip ${CMAKE_CURRENT_SOURCE_DIR}/bc_iqr_gemm_p3.hip
                ${RADIANCE_SRC}/libr4d/r4d_keyed.hip
  GPU_TARGETS gfx1100 gfx1201
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR} ${RADIANCE_SRC}/libr4d ${RADIANCE_SRC}/libquant ${RADIANCE_SRC}/kernelcommon ${CMAKE_CURRENT_SOURCE_DIR}/../../shim)   # the gfx11 instruction stand-ins (bc_gfx11_i8.h)
target_include_directories(libbciqr PRIVATE ${RADIANCE_SRC}/abi)
# libr4d builds its device code at C++17: the owned copies of its units do the same (contraction is off for every plugin: rad_add_plugin).
set_target_properties(libbciqr PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
target_link_libraries(libbciqr PRIVATE ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
# The compiled upstream host units define many symbols of their own (r4d_shape_*, r4d_fuse_*, r4d_hsimd_*): the plugin exports only
# what it exported before they were compiled in.
target_link_options(libbciqr PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
set_property(TARGET libbciqr APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
