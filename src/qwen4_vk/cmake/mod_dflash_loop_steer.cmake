# Module 3 (`vk-dflash-loop-steer`) CMake hook — EXCLUSIVE write scope of Module 3 author.
#
# Owned files:
#   - src/qwen4_vk/cmake/mod_dflash_loop_steer.cmake (this file)
#   - src/qwen4_vk/q4_vk_{dflash2,steer,loop}.{hpp,cpp}
#   - src/qwen4_vk/shaders/dflash2/*.comp
#   - src/qwen4_vk/shaders/steer/*.comp
#   - src/qwen4_vk/shaders/loop/*.comp
#   - src/qwen4_vk/tests/test_dflash_loop_steer*.cpp

set(Q4_VK_MOD3_SRCS
  "${Q4_VK_ROOT}/q4_vk_steer.cpp"
  "${Q4_VK_ROOT}/q4_vk_loop.cpp"
  "${Q4_VK_ROOT}/q4_vk_dflash2.cpp"
)

set(Q4_VK_MOD3_SHADERS
  "${Q4_VK_ROOT}/shaders/steer/steer_subblock.comp"
  "${Q4_VK_ROOT}/shaders/steer/steer_cast.comp"
  "${Q4_VK_ROOT}/shaders/loop/loop_workspace_entry.comp"
  "${Q4_VK_ROOT}/shaders/loop/loop_cross_mixer.comp"
  "${Q4_VK_ROOT}/shaders/loop/loop_think_mask.comp"
  "${Q4_VK_ROOT}/shaders/loop/loop_cd_hidden.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_capture_tap.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_quant_x.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_linear_q8.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_linear_bf16.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_gate_up_swiglu_q8.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_gate_up_swiglu_bf16.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_embed_ln0.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_rmsnorm_prep.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_gconv_in.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_gconv_res_norm.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_qkv_norm_rope.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_attn_part.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_attn_comb.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_lmhead_top16_q8_bf16.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_h512_quant.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_lmhead_top16_lnord.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_top16_merge.comp"
  "${Q4_VK_ROOT}/shaders/dflash2/dfl_sel_walk.comp"
)

list(APPEND Q4_VK_ENGINE_SRCS ${Q4_VK_MOD3_SRCS})
list(APPEND Q4_VK_ENGINE_SHADERS ${Q4_VK_MOD3_SHADERS})

q4_vk_add_unit_test(test_dflash_loop_steer
  SOURCES
    "${Q4_VK_ROOT}/tests/test_dflash_loop_steer.cpp"
    ${Q4_VK_MOD3_SRCS}
  SHADERS
    ${Q4_VK_MOD3_SHADERS}
  LABELS dflash_loop_steer
)
set_tests_properties(test_dflash_loop_steer PROPERTIES TIMEOUT 240)
