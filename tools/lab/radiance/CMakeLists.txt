cmake_minimum_required(VERSION 3.21)
project(radiance_lab LANGUAGES CXX HIP)
# Standalone lab build only. No install() or runtime-bundle dependency.
set(LEGACY_LANE_TARGETS "gfx1100;gfx1030" CACHE STRING "Compile-only legacy lane ISAs")
set(RADIANCE_ABI_INCLUDE "" CACHE PATH "Matched Radiance ABI headers")
if(NOT EXISTS "${RADIANCE_ABI_INCLUDE}/rad_abi.h")
  message(FATAL_ERROR "Set RADIANCE_ABI_INCLUDE to matched ABI headers")
endif()
add_executable(legacy-lane-bench EXCLUDE_FROM_ALL legacy_lane_bench.hip)
target_include_directories(legacy-lane-bench PRIVATE "${RADIANCE_ABI_INCLUDE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../engines/radiance/components/moe-remote")
target_compile_definitions(legacy-lane-bench PRIVATE __HIP_PLATFORM_AMD__)
set_target_properties(legacy-lane-bench PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  HIP_ARCHITECTURES "${LEGACY_LANE_TARGETS}")
