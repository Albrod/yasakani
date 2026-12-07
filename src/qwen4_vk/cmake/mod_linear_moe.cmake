# Module 1 (`vk-linear-moe`) CMake hook — EXCLUSIVE write scope of Module 1 author.
#
# Owned files:
#   - src/qwen4_vk/cmake/mod_linear_moe.cmake (this file)
#   - src/qwen4_vk/q4_vk_{weights,linear,moe}.{hpp,cpp}
#   - src/qwen4_vk/shaders/linear/*.comp
#   - src/qwen4_vk/shaders/moe/*.comp
#   - src/qwen4_vk/tests/test_linear_moe.cpp

set(Q4_VK_MOD1_SRCS
  "${Q4_VK_ROOT}/q4_vk_weights.cpp"
  "${Q4_VK_ROOT}/q4_vk_linear.cpp"
  "${Q4_VK_ROOT}/q4_vk_moe.cpp"
)

set(Q4_VK_MOD1_SHADERS
  "${Q4_VK_ROOT}/shaders/linear/embed_broadcast.comp"
  "${Q4_VK_ROOT}/shaders/linear/embed_lnord_row.comp"
  "${Q4_VK_ROOT}/shaders/linear/embed_inject_vision.comp"
  "${Q4_VK_ROOT}/shaders/linear/quant_q8.comp"
  "${Q4_VK_ROOT}/shaders/linear/linear_bf16.comp"
  "${Q4_VK_ROOT}/shaders/linear/linear_q8.comp"
  "${Q4_VK_ROOT}/shaders/linear/h512_quant.comp"
  "${Q4_VK_ROOT}/shaders/linear/h512_rot_out.comp"
  "${Q4_VK_ROOT}/shaders/linear/suppress_mask.comp"
  "${Q4_VK_ROOT}/shaders/linear/argmax_stage1.comp"
  "${Q4_VK_ROOT}/shaders/linear/argmax_stage2.comp"
  "${Q4_VK_ROOT}/shaders/linear/qsa_concat.comp"
  "${Q4_VK_ROOT}/shaders/moe/moe_router_topk.comp"
  "${Q4_VK_ROOT}/shaders/moe/moe_group_pairs.comp"
  "${Q4_VK_ROOT}/shaders/moe/lnord_gemm_k8.comp"
  "${Q4_VK_ROOT}/shaders/moe/lnord_gemm_k6.comp"
  "${Q4_VK_ROOT}/shaders/moe/lnord_gemm_k4.comp"
  "${Q4_VK_ROOT}/shaders/moe/moe_swiglu_rot.comp"
  "${Q4_VK_ROOT}/shaders/moe/moe_combine_rot.comp"
  "${Q4_VK_ROOT}/shaders/moe/shared_swiglu.comp"
  "${Q4_VK_ROOT}/shaders/moe/shared_gate_add.comp"
)

list(APPEND Q4_VK_ENGINE_SRCS ${Q4_VK_MOD1_SRCS})
list(APPEND Q4_VK_ENGINE_SHADERS ${Q4_VK_MOD1_SHADERS})

q4_vk_add_unit_test(test_linear_moe
  SOURCES
    "${Q4_VK_ROOT}/tests/test_linear_moe.cpp"
    ${Q4_VK_MOD1_SRCS}
  SHADERS
    ${Q4_VK_MOD1_SHADERS}
  LABELS linear_moe
)
set_tests_properties(test_linear_moe PROPERTIES TIMEOUT 300)
