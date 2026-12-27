# Only the model unit needs the gfx11 conversion primitives.
set(model_unit ${CMAKE_CURRENT_BINARY_DIR}/units/model_bf16.hip)
file(GENERATE OUTPUT ${model_unit} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"../r4d-src/r4d_model_bf16.hip\"\n")
set(kv_store_units ${model_unit} "${r4d}/r4d_qk_norm_rope_gate.hip")

# GLM15: the fused q/k norm, rotary and packed 16/8 store at head size 128, from libgeneric's unit with the rules in kernel-shared/packed.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${RADIANCE_SRC}/libgeneric/gen_qkv_norm_rope.hip ${r4d}/r4d_b16_kv.h)
execute_process(COMMAND ${Python3_EXECUTABLE} -B ${packed_dir}/generate.py ${RADIANCE_SRC} ${CMAKE_CURRENT_BINARY_DIR} qkv
    COMMAND_ERROR_IS_FATAL ANY)
set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/packed_qkv.hip PROPERTIES INCLUDE_DIRECTORIES "${RADIANCE_SRC}/libgeneric;${RADIANCE_SRC}/kernelcommon")

set(kv_store_rows "${CMAKE_CURRENT_LIST_DIR}/kv_store_rows.cpp")
