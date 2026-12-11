# Build the pinned upstream RDNA2 library unchanged for gfx1030.
cmake_minimum_required(VERSION 3.21)
project(libr2d_native LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree whose libr2d is built")
if(NOT EXISTS "${RADIANCE_SRC}/libr2d/CMakeLists.txt")
  message(FATAL_ERROR "libr2d: -DRADIANCE_SRC must name a radiance source tree with libr2d/")
endif()

set(RAD_GPU_TARGETS gfx1030)
add_subdirectory("${RADIANCE_SRC}/libr2d" libr2d)
