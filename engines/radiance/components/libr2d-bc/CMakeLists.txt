# libr2d-bc: libr4d-bc's one row (the rotated FP8 activation quantiser) built for gfx1030. The sources are libr4d-bc's own; the
# upstream unit is read from RADIANCE_SRC as it stands and reaches gfx10.3 through the shared compatibility header (../../shim) (included ahead
# of it by the compiler, so the unit is not edited), the same layer libr2 builds its units through.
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
set(libr2 ${CMAKE_CURRENT_SOURCE_DIR}/../libr2)   # r3_mma16.h: the gfx10.3 tile, found ahead of libr3's own
set(compat ${CMAKE_CURRENT_SOURCE_DIR}/../../shim)   # r3_compat.h

set_source_files_properties(${shared}/had_quant_act_fp8.hip PROPERTIES COMPILE_OPTIONS "-include;r3_compat.h")
rad_add_plugin(libr2d-bc kernels
  SOURCES     ${shared}/registry.cpp ${shared}/shapes.cpp
  HIP_SOURCES ${shared}/had_quant_act_fp8.hip
  GPU_TARGETS gfx1030
  INCLUDES    ${r4d} ${RADIANCE_SRC}/kernelcommon ${shared} ${libr2} ${compat})
set_target_properties(libr2d-bc PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_compile_definitions(libr2d-bc PRIVATE BC_PLUGIN_NAME="libr2d-bc" BC_PLUGIN_ARCH="gfx1030")
target_link_libraries(libr2d-bc PRIVATE ${RAD_HIP_RUNTIME})
