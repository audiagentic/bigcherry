# Use unchanged Radiance units from the selected engine source: no forked kernel source.
cmake_minimum_required(VERSION 3.21)
project(libr3d_bc LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree for native libr3d units")
if(NOT EXISTS "${RADIANCE_SRC}/libr3d/r3dh_gemm_i8a8.hip" OR
   NOT EXISTS "${RADIANCE_SRC}/libr3d/r3dh_i8_layout.cpp" OR
   NOT EXISTS "${RADIANCE_SRC}/libr3d/r3d_had_quant.hip" OR
   NOT EXISTS "${RADIANCE_SRC}/libr3d/r3d_shapes.cpp")
  message(FATAL_ERROR "libr3d-bc: -DRADIANCE_SRC must name a radiance source tree with native IQ8R units")
endif()
set(r3d "${RADIANCE_SRC}/libr3d")
set(r4d "${RADIANCE_SRC}/libr4d")
foreach(f r4d_hc_bf16.hip r4d_shapes.cpp r4d_fp8_layout.cpp r4d_hc_fp8.h r4d_hsimd.cpp r4d_hsimd_kernels.cpp)
  if(NOT EXISTS "${r4d}/${f}")
    message(FATAL_ERROR "libr3d-bc: -DRADIANCE_SRC lacks libr4d/${f}")
  endif()
endforeach()
# r3_compat.h supplies the gfx12 instructions the libr4d units use; it is read from the libr3 component, not copied.
# The E4M3 relayout's hot loop, once per CPU level, picked at run time (the same objects libr4d and libr3 link).
include("${RADIANCE_SRC}/cmake/RadSimdLevels.cmake")
rad_simd_level_objects(r4d_hsimd "${r4d}/r4d_hsimd_kernels.cpp" r4d_simd_objects
  DEFINE R4D_HSIMD_LEVEL INCLUDES "${r4d}")
set(r3_compat_dir "${CMAKE_CURRENT_SOURCE_DIR}/../libr3")

rad_add_plugin(libr3d-bc kernels
  SOURCES     "${CMAKE_CURRENT_SOURCE_DIR}/registry.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/layout.cpp"
              "${CMAKE_CURRENT_SOURCE_DIR}/shapes.cpp"
              "${CMAKE_CURRENT_SOURCE_DIR}/hc_shapes.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/hc_layout.cpp"
              "${CMAKE_CURRENT_SOURCE_DIR}/hc_host.cpp" "${r4d}/r4d_hsimd.cpp" ${r4d_simd_objects}
  HIP_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/launcher.hip"
              "${CMAKE_CURRENT_SOURCE_DIR}/had_quant_act_fp8.hip"
              "${CMAKE_CURRENT_SOURCE_DIR}/hc_read.hip"
  GPU_TARGETS gfx1100
  INCLUDES    ${r3d} ${r4d} ${RADIANCE_SRC}/libquant ${RADIANCE_SRC}/kernelcommon ${r3_compat_dir}
              ${CMAKE_CURRENT_SOURCE_DIR})
# HIP instantiates weak kernel-template symbols with public visibility despite
# HIP_VISIBILITY_PRESET; a version script enforces the export boundary at link.
set_target_properties(libr3d-bc PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(libr3d-bc PRIVATE ${RAD_HIP_RUNTIME})
target_link_options(libr3d-bc PRIVATE
  "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
  "LINKER:--no-undefined")
set_property(TARGET libr3d-bc APPEND PROPERTY LINK_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
