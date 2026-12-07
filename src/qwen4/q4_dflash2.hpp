// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B External DFlash2 Block Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`)
// Clean, self-contained C++ API designed to plug directly into `EngineQwen4`.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace yskn_q4 {

#if defined(YSKN_HIP_RDNA4)
struct Q4HeadScreenTable;
#endif

// Unified linear / table weight descriptor matching `EngineQwen4`'s `Q4Weight` layout
// (dtype: 0=F32, 1=BF16, 2=Q8_32).
struct DFlashWeight {
  int dtype = 1;                  // 1=BF16, 2=Q8_32, 3=NVFP4, 9=LNORD_K8, 10=LNORD_ROW
  int rows = 0;                   // N
  int cols = 0;                   // K
  const void* data = nullptr;     // GPU pointer
  const void* scale = nullptr;    // GPU pointer (Q8/NVFP4/LNORD tau or sc)
  const float* outer = nullptr;   // NVFP4 outer scale
  const uint16_t* lut8 = nullptr;     // LNORD [4096] packed 2x int8 LUT
  const uint16_t* lut_f16 = nullptr;  // LNORD [4096, 2] FP16 LUT (embed)
  const int8_t* sg_in = nullptr;      // LNORD [2048] H512 input signs
  int lnord_k = 0;                    // LNORD K in {4, 6, 8}
};

struct DFlash2Config {
  int layers = 5;
  int hidden = 2048;
  int intermediate = 6144;
  int heads = 16;
  int kv_heads = 2;
  int head_dim = 128;
  int vocab = 248320;
  int sliding_window = 2048;
  int block_size = 8;
  int mask_token_id = 248077;
  int conv_taps = 2;
  int conv_group_size = 16;
  int selector_rank = 256;
  int selector_top_k = 16;
  bool is_causal = true;
  float eps = 1e-6f;
  float rope_theta = 10000000.0f;
  float output_multiplier = 1.0f;
  std::array<int, 5> target_layer_ids = {19, 23, 27, 31, 35};
  std::string mode;
};

class Q4DFlash2 {
 public:
  static constexpr int kLayers = 5;
  static constexpr int kH = 2048;
  static constexpr int kI = 6144;
  static constexpr int kNH = 16;
  static constexpr int kNKV = 2;
  static constexpr int kHD = 128;
  static constexpr int kWin = 2048;
  static constexpr int kBlockSize = 8;
  static constexpr int kNumDraft = 7;  // block_size - 1
  static constexpr int kConvGroups = kH / 16;  // 128
  static constexpr int kConvDyn = 2 * 2 * kConvGroups;  // 512
  static constexpr int kSelRank = 256;
  static constexpr int kSelTopK = 16;
  static constexpr int kLmHeadGroups = 1020;  // 170 SMs x 6 exact (zero tail wave on RTX 5090; ceil(248320/1020)=244 <= 256)

  Q4DFlash2() = default;
  ~Q4DFlash2();

  Q4DFlash2(const Q4DFlash2&) = delete;
  Q4DFlash2& operator=(const Q4DFlash2&) = delete;

  // Load `.yskn` (YQD2 BF16 or Q8_32) onto GPU and bind target shared `embed_tokens`.
  // Fixed scratch & KV ring buffers are allocated once (CUDA Graph safe).
  void init(const std::string& yskn_path, const DFlashWeight& embed_tokens,
            cudaStream_t stream = nullptr, int max_capture_tokens = 64);

  // Clear draft circular KV cache and reset KV position to 0.
  void reset();

  // Check if target model layer `layer` (0-indexed) is in `target_layer_ids` ([19,23,27,31,35]).
  int tap_slot(int layer) const;
  bool is_tap_layer(int layer) const { return tap_slot(layer) >= 0; }

  // Capture 4-stream target hidden state `d_H_4stream` ([n_tokens, 4 * 2048] FP32) at entry of `layer`.
  // No-op if `layer` is not a target tap layer.
  // Writes 4-stream mean directly into fixed staging buffer at rows [row_offset .. row_offset + n_tokens - 1].
  void capture_tap(int layer, const float* d_H_4stream, int n_tokens = 1, int row_offset = 0);

  // Capture already-collapsed 1-stream tap [n_tokens, 2048] FP32 (for tests / pre-averaged inputs).
  void capture_tap_1stream(int layer, const float* d_h_2048, int n_tokens = 1, int row_offset = 0);

  // Materialize `n_accept` staged context tokens into all 5 layers' circular BF16 KV cache.
  // If `pos0 < 0`, appends starting at internal `kv_pos_`. Updates `kv_pos_ = start + n_accept`.
  void commit_kv(int n_accept, int pos0 = -1, bool use_graph = true);

  // Record device-parameterized `commit_kv` kernels for `*d_n_commit` (1..8) directly onto an arbitrary stream `s`
  // reading start position from device scalar `d_cpos` (single CUDA-Graph fork/join capture safe for all n=1..8!).
  // Caller updates logical position via `set_kv_pos(pos0 + n_accept)`.
  void record_commit_kv_dyn(const int32_t* d_n_commit, const int32_t* d_cpos, cudaStream_t s);
#if defined(YSKN_HIP_RDNA4)
  // Same as record_commit_kv_dyn but supports *d_n_commit up to 16 (two 8-row halves for M=16 verify).
  void record_commit_kv_dyn16(const int32_t* d_n_commit, const int32_t* d_cpos, cudaStream_t s);
#endif
  void set_kv_pos(int new_pos) { kv_pos_ = new_pos; }

  // Async 1-thread GPU write of int32 scalars (zero H2D staging overhead).
  static void set_int_async(int32_t* d0, int32_t v0, cudaStream_t s);
  static void set_two_ints_async(int32_t* d0, int32_t v0, int32_t* d1, int32_t v1, cudaStream_t s);
  struct Int8Pack {
    int32_t v[8];
  };
  static void set_verify_ids8_pos_async(int32_t* d_ids8, const int32_t ids8[8],
                                        int32_t* d_pos, int32_t pos, cudaStream_t s);
#if defined(YSKN_HIP_RDNA4)
  struct Int16Pack {
    int32_t v[16];
  };
  static void set_verify_ids16_pos_async(int32_t* d_ids16, const int32_t ids16[16],
                                         int32_t* d_pos, int32_t pos, cudaStream_t s);
#endif

  // Draft 7 parallel tokens from anchor `prev_tok` at position `pos` using shared target `d_lm_head`.
  // Copies the 7 drafted token IDs back to host `out_toks[7]` (synchronizes stream).
  void draft_block(int32_t prev_tok, int pos, int32_t out_toks[7],
                   const DFlashWeight& d_lm_head, bool use_graph = true);

  // Async device-side draft (zero host sync; ideal inside `EngineQwen4` speculative loop).
  // Reads anchor token from `d_prev_tok`, position from `d_pos`, writes 7 IDs to `d_out_toks_7`.
  void draft_block_async(const int32_t* d_prev_tok, const int32_t* d_pos,
                         int32_t* d_out_toks_7, const DFlashWeight& d_lm_head,
                         bool use_graph = true);

  // Run only the 5-layer backbone + final norm (outputs in `d_hf()` [7, 2048]), useful for profiling/tests.
  void draft_backbone_async(int32_t prev_tok, int pos, bool use_graph = true);

  // Destroy cached CUDA graphs (automatically called on destruction or if lm_head pointer changes).
  void destroy_graphs();
#if defined(YSKN_HIP_RDNA4)
  void set_head_screen(const Q4HeadScreenTable* hs) { head_screen_ = hs; }
#endif

  // Accessors & diagnostic buffers (for parity verification)
  const DFlash2Config& config() const { return cfg_; }
  int kv_pos() const { return kv_pos_; }
  // The circular KV ring of drafter layer `l` (0..kLayers-1), [kNKV, kWin, kHD] BF16 (saved conversation state).
  uint16_t* ring_k(int l) const { return rk_[l]; }
  uint16_t* ring_v(int l) const { return rv_[l]; }
  static constexpr size_t kRingBytes = size_t(kNKV) * kWin * kHD * sizeof(uint16_t);
  size_t vram_bytes() const { return vram_bytes_; }
  cudaStream_t stream() const { return st_; }

  const float* d_ctx_h() const { return d_ctx_h_; }
  const float* d_h_block() const { return d_h_; }
  const float* d_hf() const { return d_hf_; }
  const float* d_top_vals() const { return d_top_vals_; }
  const int32_t* d_top_ids() const { return d_top_ids_; }
  const float* d_hp() const { return d_hp_; }
  const float* d_sel_scores() const { return d_sel_scores_; }
  const int32_t* d_out_toks() const { return d_out_toks_; }

 private:
  struct LayerWeights {
    const uint16_t* ln1 = nullptr;
    const uint16_t* ln2 = nullptr;
    const uint16_t* q_norm = nullptr;
    const uint16_t* k_norm = nullptr;
    const uint16_t* abase = nullptr;  // [2, 2, 2048] BF16
    const uint16_t* mbase = nullptr;  // [2, 2, 2048] BF16
    DFlashWeight akp{};               // [512, 2048]
    DFlashWeight mkp{};               // [512, 2048]
    DFlashWeight qkv{};               // [2560, 2048] (rows [2048:2560] = kv_only!)
    DFlashWeight kv_slice{};          // [512, 2048] zero-copy view into qkv[2048:2560]
    DFlashWeight o{};                 // [2048, 2048]
    DFlashWeight gate_up{};           // [12288, 2048] interleaved [g0, u0, ...]
    DFlashWeight down{};              // [2048, 6144]
  };

  void* alloc_gpu(size_t bytes);
  void release_all();
  void run_commit_chunk(int row_off, int m, const int32_t* d_cpos, cudaStream_t s);
  void run_backbone_body(const int32_t* d_prev_tok, const int32_t* d_pos);
  void run_head_select_body(const DFlashWeight& lm_head, const int32_t* d_prev_tok, int32_t* d_out_toks);

  DFlash2Config cfg_{};
  DFlashWeight embed_{};
  cudaStream_t st_ = nullptr;
  bool owns_stream_ = false;
  int max_cap_t_ = 64;
  int kv_pos_ = 0;
  size_t vram_bytes_ = 0;
  std::vector<void*> allocs_;

  // Weights
  DFlashWeight fc_{};
  const uint16_t* hidden_norm_ = nullptr;
  const uint16_t* final_norm_ = nullptr;
  std::array<LayerWeights, kLayers> layers_{};
  const uint16_t* sel_hp_ = nullptr;  // [256, 2048] BF16
  DFlashWeight sel_pred_{};           // [V, 256] BF16 or Q8_32
  DFlashWeight sel_succ_{};           // [V, 256] BF16 or Q8_32

  // Circular BF16 KV cache per layer: [kNKV, kWin, kHD]
  std::array<uint16_t*, kLayers> rk_{};
  std::array<uint16_t*, kLayers> rv_{};

  // Fixed GPU buffers (CUDA Graph safe)
#if defined(YSKN_HIP_RDNA4)
  const Q4HeadScreenTable* head_screen_ = nullptr;
  int32_t* d_n0_ = nullptr;        // [1] split commit16 low chunk count (min(8, n))
  int32_t* d_n1_ = nullptr;        // [1] split commit16 high chunk count (max(0, n-8))
  int32_t* d_cpos1_ = nullptr;     // [1] split commit16 high chunk pos (*d_cpos + 8)
#endif
  float* d_tap_buf_ = nullptr;     // [max_cap_t_, 5 * 2048]
  float* d_yfc_ = nullptr;         // [max_cap_t_, 2048]
  float* d_ctx_h_ = nullptr;       // [max_cap_t_, 2048]
  float* d_kv_ctx_ = nullptr;      // [max_cap_t_, 512]
  int32_t* d_cpos_ = nullptr;      // [1]

  int32_t* d_prev_tok_ = nullptr;  // [1]
  int32_t* d_pos_ = nullptr;       // [1]
  int32_t* d_ids_ = nullptr;       // [8]
  float* d_h_ = nullptr;           // [8, 2048]
  float* d_x1_ = nullptr;          // [8, 2048]
  float* d_xin_ = nullptr;         // [8, 2048]
  float* d_dyn_ = nullptr;         // [8, 512]
  float* d_qkv_ = nullptr;         // [8, 2560]
  float* d_q_ = nullptr;           // [8, 16, 128]
  float* d_kblk_ = nullptr;        // [8, 2, 128]
  float* d_vblk_ = nullptr;        // [8, 2, 128]
  float* d_apart_ = nullptr;       // [33, 16, 8, 132]
  float* d_attn_out_ = nullptr;    // [8, 2048]
  float* d_proj_out_ = nullptr;    // [8, 2048]
  float* d_act_ = nullptr;         // [8, 6144]
  int8_t* d_qx_ = nullptr;         // [8, 10240] pre-quantized Q8_32 activation scratch (L1/L2 hot!)
  float* d_xs_ = nullptr;          // [8, 320]   pre-quantized Q8_32 block scales
  uint16_t* d_x_bf16_ = nullptr;   // [8, 10240] BF16 activation scratch for mma.sync.m16n8k16
  float* d_hf_ = nullptr;          // [7, 2048]
  float* d_hp_ = nullptr;          // [7, 256]

  // Fused lm_head -> partial top-16 -> final top-16 -> selector
  float* d_part_val_ = nullptr;    // [7, 512, 16]
  int32_t* d_part_id_ = nullptr;   // [7, 512, 16]
  float* d_top_vals_ = nullptr;    // [7, 16]
  int32_t* d_top_ids_ = nullptr;   // [7, 16]
  float* d_sel_scores_ = nullptr;  // [7, 16]
  int32_t* d_out_toks_ = nullptr;  // [7]
  int32_t* h_pin_toks_ = nullptr;  // pinned host [7] for low-latency D2H

  // CUDA Graphs (fixed-address replay)
  cudaGraphExec_t backbone_graph_ = nullptr;
  cudaGraphExec_t draft_graph_ = nullptr;
  const void* draft_graph_lmhead_data_ = nullptr;
  int draft_graph_lmhead_dtype_ = -1;
  const int32_t* draft_graph_prev_ptr_ = nullptr;
  const int32_t* draft_graph_pos_ptr_ = nullptr;
  int32_t* draft_graph_out_ptr_ = nullptr;
  std::array<cudaGraphExec_t, 9> commit_graphs_{};  // n = 1..8
};

}  // namespace yskn_q4
