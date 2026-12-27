# libr4d's KV-store units (RCS29 S08e part 3): r4d_model_bf16.hip (kv_store_fp8, kv_store_page16_b16i8 launchers) and r4d_qk_norm_rope_gate.hip, no rewrite of either, through the
# same shim headers as the attention units.
set(kv_store_wrappers)
foreach(u model_bf16:r4d_model_bf16 qk_norm:r4d_qk_norm_rope_gate)
  string(REPLACE ":" ";" parts ${u})
  list(GET parts 0 wname)
  list(GET parts 1 src)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${wname}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"../r4d-src/${src}.hip\"\n")
  list(APPEND kv_store_wrappers ${w})
endforeach()

# GLM15: the fused q/k norm, rotary and packed 16/8 store at head size 128, from libgeneric's unit with the rules in kernel-shared/packed.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${RADIANCE_SRC}/libgeneric/gen_qkv_norm_rope.hip ${r4d}/r4d_b16_kv.h)
execute_process(COMMAND ${Python3_EXECUTABLE} -B ${packed_dir}/generate.py ${RADIANCE_SRC} ${CMAKE_CURRENT_BINARY_DIR} qkv
    COMMAND_ERROR_IS_FATAL ANY)
set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/packed_qkv.hip PROPERTIES INCLUDE_DIRECTORIES "${RADIANCE_SRC}/libgeneric;${RADIANCE_SRC}/kernelcommon")

set(kv_store_rows "${CMAKE_CURRENT_LIST_DIR}/kv_store_rows.cpp")
