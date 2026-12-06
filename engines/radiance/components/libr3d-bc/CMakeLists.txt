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

rad_add_plugin(libr3d-bc kernels
  SOURCES     "${CMAKE_CURRENT_SOURCE_DIR}/registry.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/layout.cpp"
              "${CMAKE_CURRENT_SOURCE_DIR}/shapes.cpp"
  HIP_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/launcher.hip"
              "${CMAKE_CURRENT_SOURCE_DIR}/had_quant_act_fp8.hip"
  GPU_TARGETS gfx1100
  INCLUDES    ${r3d} ${RADIANCE_SRC}/kernelcommon ${CMAKE_CURRENT_SOURCE_DIR})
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
