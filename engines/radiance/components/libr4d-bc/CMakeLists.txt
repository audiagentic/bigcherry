# The unit includes upstream's own .hip and compiles upstream's own shape hooks from RADIANCE_SRC: nothing of it is
# copied into BigCherry or rewritten.
cmake_minimum_required(VERSION 3.21)
project(libr4d_bc LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree (libr4d is read from it)")
if(NOT EXISTS "${RADIANCE_SRC}/libr4d/r4d_quant_act_fp8.hip")
  message(FATAL_ERROR "libr4d-bc: -DRADIANCE_SRC must name a radiance source tree")
endif()
set(r4d ${RADIANCE_SRC}/libr4d)

rad_add_plugin(libr4d-bc kernels
  SOURCES     "${CMAKE_CURRENT_SOURCE_DIR}/registry.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/shapes.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/extra_rows.cpp"
  HIP_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/had_quant_act_fp8.hip"
  GPU_TARGETS gfx1201
  INCLUDES    ${r4d} ${RADIANCE_SRC}/kernelcommon ${CMAKE_CURRENT_SOURCE_DIR})
# The included upstream unit exports several r4d_* entry points in its original
# form. Keep them private: only the standard rad_plugin/rad_kernel ABI is visible.
set_target_properties(libr4d-bc PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_compile_definitions(libr4d-bc PRIVATE BC_PLUGIN_NAME="libr4d-bc" BC_PLUGIN_ARCH="gfx1201")
target_link_libraries(libr4d-bc PRIVATE ${RAD_HIP_RUNTIME})
