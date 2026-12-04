# Extend the existing native target; materialize owned rules only in the build tree.
if(TARGET libr4d)
  set(_w4nl "${CMAKE_CURRENT_LIST_DIR}/../libr3")
  set(_w4nl_out "${CMAKE_BINARY_DIR}/bc-w4nl")
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(COMMAND ${Python3_EXECUTABLE} ${_w4nl}/r3_rewrite.py
    --source ${CMAKE_SOURCE_DIR}/libr4d --rules ${_w4nl}/w4nl/rewrites.txt
    --native ${_w4nl}/w4nl --out ${_w4nl_out}
    RESULT_VARIABLE _w4nl_rc)
  if(NOT _w4nl_rc EQUAL 0)
    message(FATAL_ERROR "W4NL64 native rewrite failed")
  endif()
  get_target_property(_w4nl_sources libr4d SOURCES)
  set(_w4nl_original "${CMAKE_SOURCE_DIR}/libr4d/r4d_moe.hip")
  list(FIND _w4nl_sources "${_w4nl_original}" _w4nl_index)
  if(_w4nl_index EQUAL -1)
    message(FATAL_ERROR "libr4d no longer owns r4d_moe.hip")
  endif()
  list(REMOVE_AT _w4nl_sources ${_w4nl_index})
  list(APPEND _w4nl_sources "${_w4nl_out}/r4d_moe.hip")
  set_property(TARGET libr4d PROPERTY SOURCES "${_w4nl_sources}")
  target_include_directories(libr4d PRIVATE "${_w4nl}")
  set_property(SOURCE "${_w4nl_out}/r4d_moe.hip" DIRECTORY "${CMAKE_SOURCE_DIR}/libr4d"
    APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
  file(GLOB _w4nl_inputs CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/libr4d/*.hip
    ${CMAKE_SOURCE_DIR}/libr4d/*.h ${CMAKE_SOURCE_DIR}/libr4d/*.cpp ${CMAKE_SOURCE_DIR}/libr4d/*.inc)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_w4nl_inputs}
    "${_w4nl}/r3_rewrite.py" "${_w4nl}/w4nl/r4d_moe.hip.rw" "${_w4nl}/w4nl/rewrites.txt")
endif()
