# Module 2 (`vk-attn-gdn-hc`) CMake hook — EXCLUSIVE write scope of Module 2 author.
#
# Owned files:
#   - src/qwen4_vk/cmake/mod_attn_gdn_hc.cmake (this file)
#   - src/qwen4_vk/q4_vk_{hc_ple,gdn,qsa}.{hpp,cpp}
#   - src/qwen4_vk/shaders/hc_ple/*.comp
#   - src/qwen4_vk/shaders/gdn/*.comp
#   - src/qwen4_vk/shaders/qsa/*.comp
#   - src/qwen4_vk/tests/test_attn_gdn_hc*.cpp

set(Q4_VK_MOD2_SRCS
  "${Q4_VK_ROOT}/q4_vk_hc_ple.cpp"
  "${Q4_VK_ROOT}/q4_vk_gdn.cpp"
  "${Q4_VK_ROOT}/q4_vk_qsa.cpp"
)

set(Q4_VK_MOD2_SHADERS
  # HC & Layer-1 PLE
  "${Q4_VK_ROOT}/shaders/hc_ple/hc_norm.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/hc_quant_q8.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/hc_down_inj_q8.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/hc_down_inj_bf16.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/hc_up_mix_q8.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/hc_up_mix_bf16.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/hc_combine_norm.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/stream_mean.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/ple_gate_norm.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/ple_dilated_conv.comp"
  "${Q4_VK_ROOT}/shaders/hc_ple/ple_commit_conv.comp"
  # 30L Gated DeltaNet (GDN)
  "${Q4_VK_ROOT}/shaders/gdn/gdn_conv_l2_ab.comp"
  "${Q4_VK_ROOT}/shaders/gdn/gdn_state_recur.comp"
  "${Q4_VK_ROOT}/shaders/gdn/gdn_wy_stage1.comp"
  "${Q4_VK_ROOT}/shaders/gdn/gdn_wy_stage2.comp"
  "${Q4_VK_ROOT}/shaders/gdn/gdn_norm_gate.comp"
  "${Q4_VK_ROOT}/shaders/gdn/gdn_conv_commit.comp"
  "${Q4_VK_ROOT}/shaders/gdn/gdn_S_commit.comp"
  # 10L QSA Sparse Attention + RotG4-256 + FP8 Indexer
  "${Q4_VK_ROOT}/shaders/qsa/qsa_prep_rotg4.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_prep_bf16.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_idx_score.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_idx_topk512.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_attn_split_rotg4.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_attn_split_bf16.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_attn_combine.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_verify_snap.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_verify_restore_ring.comp"
  "${Q4_VK_ROOT}/shaders/qsa/qsa_verify_restore_idx.comp"
)

list(APPEND Q4_VK_ENGINE_SRCS ${Q4_VK_MOD2_SRCS})
list(APPEND Q4_VK_ENGINE_SHADERS ${Q4_VK_MOD2_SHADERS})

q4_vk_add_unit_test(test_attn_gdn_hc
  SOURCES
    "${Q4_VK_ROOT}/tests/test_attn_gdn_hc.cpp"
    ${Q4_VK_MOD2_SRCS}
  SHADERS
    ${Q4_VK_MOD2_SHADERS}
  LABELS attn_gdn_hc
)
set_tests_properties(test_attn_gdn_hc PROPERTIES TIMEOUT 240)
