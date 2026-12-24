# KSR11: experimental gfx1030 rows. Unchanged libr4d units compiled through the compatibility header, as they were in libr2d-bc;
# KSR12: upstream's RDNA2 IQR expert unit, included natively (no compatibility header).
cmake_minimum_required(VERSION 3.21)
project(libr2d_exp LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree (libr4d is read from it)")
set(r4d ${RADIANCE_SRC}/libr4d)
set(latent "${RADIANCE_SRC}/arch/mistrallarge5/rad_block_latent_moe.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${latent}")
if(EXISTS "${latent}")
  file(STRINGS "${latent}" grouped_helper REGEX "NCK06_LATENT_PUBLISH")
endif()
if(NOT grouped_helper)
  message(FATAL_ERROR "libr2d-exp: -DRADIANCE_SRC must name a radiance source tree whose architecture publishes latent activations")
endif()
set(tile ${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/gfx1030)   # r3_mma16.h and the quantiser unit, shared with libr2d-bc
set(compat ${CMAKE_CURRENT_SOURCE_DIR}/../../shim)

foreach(unit r4d_moe_mxfp4 r4d_nemochonk_elem_bf16)
  set(wrapper "${CMAKE_CURRENT_BINARY_DIR}/units/${unit}.hip")
  file(GENERATE OUTPUT "${wrapper}" CONTENT "#include <${unit}.hip>\n")
  set_source_files_properties("${wrapper}" PROPERTIES COMPILE_OPTIONS "-include;r3_compat.h")
  list(APPEND mxfp4_units "${wrapper}")
endforeach()
include("${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/mxfp4/mxfp4_shape.cmake")
mxfp4_shape("${r4d}")
# BC_MXFP4: the quantiser unit's group-32 launcher.
set_source_files_properties(registry.cpp ${tile}/had_quant_act_fp8.hip PROPERTIES COMPILE_DEFINITIONS BC_MXFP4=1
  INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}")

include(${RADIANCE_SRC}/cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r4d_hsimd ${r4d}/r4d_hsimd_kernels.cpp r4d_simd_objects DEFINE R4D_HSIMD_LEVEL INCLUDES ${r4d})
# KSR12: the bounded IQR expert GEMM includes upstream's RDNA2 unit and headers by their libr2d/ path.
set_source_files_properties(moe_iqr_bounded.hip moe_iqr_bounded_layout.cpp PROPERTIES INCLUDE_DIRECTORIES "${RADIANCE_SRC}")
rad_add_plugin(libr2d-exp kernels
  SOURCES     registry.cpp moe_iqr_bounded_layout.cpp ${r4d}/r4d_shapes.cpp ${r4d}/r4d_layout.cpp ${r4d}/r4d_fp8_layout.cpp ${r4d}/r4d_iqr_layout.cpp ${r4d}/r4d_hsimd.cpp ${r4d_simd_objects}
  HIP_SOURCES ${mxfp4_units} ${tile}/had_quant_act_fp8.hip moe_iqr_bounded.hip
  GPU_TARGETS gfx1030
  INCLUDES    ${r4d} ${RADIANCE_SRC}/kernelcommon ${RADIANCE_SRC}/abi ${RADIANCE_SRC}/libquant ${tile} ${compat})
target_compile_definitions(libr2d-exp PRIVATE R2_EXPERIMENTAL_I8=1)
target_compile_options(libr2d-exp PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-mno-wavefrontsize64>)
set_target_properties(libr2d-exp PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(libr2d-exp PRIVATE ${RAD_HIP_RUNTIME})
target_link_options(libr2d-exp PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map" "LINKER:--no-undefined")
set_property(TARGET libr2d-exp APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")

find_package(Python3 REQUIRED COMPONENTS Interpreter)
include(CTest)
if(BUILD_TESTING)
  get_filename_component(repo "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  add_custom_target(libr2d_exp_rows DEPENDS libr2d-exp)
  add_test(NAME libr2d_exp_rows
    COMMAND ${Python3_EXECUTABLE} -m tools.tests.release.experimental_rows ${CMAKE_CURRENT_SOURCE_DIR} $<TARGET_FILE:libr2d-exp>
    WORKING_DIRECTORY ${repo})
  set_tests_properties(libr2d_exp_rows PROPERTIES ENVIRONMENT "PYTHONPATH=${repo}/tools:${repo}")
endif()
