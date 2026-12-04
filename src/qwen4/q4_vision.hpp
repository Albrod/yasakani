// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Native Multimodal Vision Tower Engine (C++ / CUDA API)
//
// Architecture:
//   - PatchEmbed: Conv3d(3 -> 1152, k=[2, 16, 16], s=[2, 16, 16], bias)
//   - PosEmbed:   [2304, 1152] (48x48), bilinear align_corners=True
//   - Axial 2D RoPE: head_dim=72 (36 H + 36 W, theta=10000.0, rotate_half non-interleaved)
//   - 27 ViT Blocks: LayerNorm(1152, 1e-6) + Bidirectional FlashAttn(16 heads, d=72)
//                    + LayerNorm(1152, 1e-6) + MLP(1152 -> 4304 -> 1152, gelu_pytorch_tanh, bias)
//   - 2x2 Patch Merger: LayerNorm(1152, 1e-6) -> view(-1, 4608)
//                       -> Linear(4608 -> 4608, bias) + exact GELU -> Linear(4608 -> 2048, bias)
//   - Supports lossless BF16 (0.83 GiB), Q8_32 (0.45 GiB), and OCP MXFP8 (0.43 GiB) YQV4 sidecars
//     with on-demand load() / unload() and 3D MRoPE position ID helper.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace yskn_q4 {

// Fixed Qwen4-35B-A3B Vision Tower dimensions
constexpr int kVisDepth       = 27;
constexpr int kVisHidden      = 1152;
constexpr int kVisInter       = 4304;
constexpr int kVisInterPad    = 4320;  // 135 * 32 for Q8_32 / MXFP8
constexpr int kVisHeads       = 16;
constexpr int kVisHeadDim     = 72;
constexpr int kVisHeadDimPad  = 80;    // 5 * 16 for mma.sync m16n8k16
constexpr int kVisQkvDim      = 3456;  // 3 * 1152
constexpr int kVisPatch       = 16;
constexpr int kVisTemporal    = 2;
constexpr int kVisInCh        = 3;
constexpr int kVisPatchDim    = 1536;  // 3 * 2 * 16 * 16
constexpr int kVisMerge       = 2;
constexpr int kVisMergedDim   = 4608;  // 4 * 1152
constexpr int kVisOutDim      = 2048;  // Language model hidden_size
constexpr int kVisPosGrid     = 48;    // sqrt(2304)
constexpr int kVisNumPosEmbed = 2304;

// Multimodal special token IDs from config.json
constexpr int64_t kVisStartTokenId = 248053;
constexpr int64_t kVisEndTokenId   = 248054;
constexpr int64_t kVisImageTokenId = 248056;
constexpr int64_t kVisVideoTokenId = 248057;

// ---------------------------------------------------------------------------
// 3D MRoPE Position IDs Helper (exact match with `Qwen4MoeModel.get_rope_index`)
// ---------------------------------------------------------------------------
struct GridTHW {
  int t = 1;
  int h = 0;
  int w = 0;
};

struct MRoPEPositions {
  std::vector<int64_t> pos_t;       // [T]
  std::vector<int64_t> pos_h;       // [T]
  std::vector<int64_t> pos_w;       // [T]
  int64_t mrope_position_delta = 0; // decode step k uses pos = k + delta
};

// Computes 3D MRoPE position_ids [3, T] and mrope_position_delta for a single sequence
// containing interleaved text, image (<|image_pad|>), and video (<|video_pad|>) tokens.
// Matches `Qwen4MoeModel.get_rope_index` bit-for-bit, including splitting video_grid_thw
// into per-temporal-step (1, H, W) runs separated by timestamp text tokens.
inline MRoPEPositions compute_mrope_position_ids(
    const std::vector<int64_t>& input_ids,
    const std::vector<GridTHW>& image_grids,
    const std::vector<GridTHW>& video_grids = {},
    int spatial_merge_size = kVisMerge,
    int64_t image_token_id = kVisImageTokenId,
    int64_t video_token_id = kVisVideoTokenId) {
  MRoPEPositions out;
  const size_t T = input_ids.size();
  out.pos_t.reserve(T);
  out.pos_h.reserve(T);
  out.pos_w.reserve(T);

  // Split video grids along temporal axis (each temporal step is bracketed by timestamp tokens).
  std::vector<GridTHW> split_videos;
  for (const auto& vg : video_grids) {
    for (int f = 0; f < vg.t; ++f) {
      split_videos.push_back(GridTHW{1, vg.h, vg.w});
    }
  }

  size_t img_cursor = 0;
  size_t vid_cursor = 0;
  int64_t current_pos = 0;
  int64_t max_pos = -1;

  auto tok_type = [&](int64_t id) -> int {
    if (id == image_token_id) return 1;
    if (id == video_token_id) return 2;
    return 0;
  };

  size_t i = 0;
  while (i < T) {
    const int mod = tok_type(input_ids[i]);
    size_t j = i + 1;
    while (j < T && tok_type(input_ids[j]) == mod) ++j;
    const size_t run_len = j - i;

    if (mod == 0) {
      for (size_t k = 0; k < run_len; ++k) {
        const int64_t p = current_pos + static_cast<int64_t>(k);
        out.pos_t.push_back(p);
        out.pos_h.push_back(p);
        out.pos_w.push_back(p);
        if (p > max_pos) max_pos = p;
      }
      current_pos += static_cast<int64_t>(run_len);
    } else {
      GridTHW g{};
      if (mod == 1) {
        if (img_cursor >= image_grids.size()) {
          throw std::runtime_error("compute_mrope_position_ids: more image token runs than image_grids");
        }
        g = image_grids[img_cursor++];
      } else {
        if (vid_cursor >= split_videos.size()) {
          throw std::runtime_error("compute_mrope_position_ids: more video token runs than video_grids");
        }
        g = split_videos[vid_cursor++];
      }
      const int lt = g.t;
      const int lh = g.h / spatial_merge_size;
      const int lw = g.w / spatial_merge_size;
      const size_t expected = static_cast<size_t>(lt) * static_cast<size_t>(lh) * static_cast<size_t>(lw);
      if (expected != run_len) {
        throw std::runtime_error("compute_mrope_position_ids: vision token run length does not match grid_thw");
      }
      for (int ti = 0; ti < lt; ++ti) {
        for (int hi = 0; hi < lh; ++hi) {
          for (int wi = 0; wi < lw; ++wi) {
            const int64_t pt = current_pos + ti;
            const int64_t ph = current_pos + hi;
            const int64_t pw = current_pos + wi;
            out.pos_t.push_back(pt);
            out.pos_h.push_back(ph);
            out.pos_w.push_back(pw);
            max_pos = std::max(max_pos, std::max(pt, std::max(ph, pw)));
          }
        }
      }
      current_pos += static_cast<int64_t>(std::max(g.h, g.w) / spatial_merge_size);
    }
    i = j;
  }

  out.mrope_position_delta = (T > 0) ? (max_pos + 1 - static_cast<int64_t>(T)) : 0;
  return out;
}

// ---------------------------------------------------------------------------
// Qwen4VisionEngine: GPU Vision Tower with On-Demand Load / Unload
// ---------------------------------------------------------------------------
class Qwen4VisionEngine {
 public:
  Qwen4VisionEngine();
  ~Qwen4VisionEngine();

  Qwen4VisionEngine(const Qwen4VisionEngine&) = delete;
  Qwen4VisionEngine& operator=(const Qwen4VisionEngine&) = delete;

  // Load weights from a YQV4 `.yskn` sidecar file (BF16 / Q8_32 / MXFP8 auto-detected)
  // and reserve scratch for up to `initial_max_patches` (grows automatically if a larger image arrives).
  bool load(const std::string& yskn_path,
            int initial_max_patches = 4096,
            cudaStream_t stream = nullptr,
            std::string* err = nullptr);

  // Free all GPU weights & scratch immediately (for on-demand multimodal sessions).
  void unload();

  bool is_loaded() const;
  std::string mode() const;
  size_t weight_bytes() const;
  size_t scratch_bytes() const;

  // Enable/disable stage capture (for parity debugging).
  void set_capture(bool on);

  // Encode pre-patchified float32 patches [S, 1536] where S = grid_t * grid_h * grid_w
  // into device BF16 buffer `d_out_bf16` [S / 4, 2048].
  bool encode_image(const float* rgb_patches_f32,
                    int grid_t, int grid_h, int grid_w,
                    uint16_t* d_out_bf16,
                    bool is_device_input = false,
                    cudaStream_t stream = nullptr,
                    std::string* err = nullptr);

  // Encode pre-patchified BF16 patches [S, 1536] into device BF16 buffer `d_out_bf16` [S / 4, 2048].
  bool encode_image_bf16(const uint16_t* rgb_patches_bf16,
                         int grid_t, int grid_h, int grid_w,
                         uint16_t* d_out_bf16,
                         bool is_device_input = false,
                         cudaStream_t stream = nullptr,
                         std::string* err = nullptr);

  // Encode raw uint8 RGB frame(s) [n_frames, height_px, width_px, 3] (height_px, width_px multiples of 32).
  // Runs normalization + patchification + Vision Tower directly on GPU.
  bool encode_rgb_u8(const uint8_t* rgb_frames_u8,
                     int n_frames, int height_px, int width_px,
                     uint16_t* d_out_bf16,
                     bool is_device_input = false,
                     cudaStream_t stream = nullptr,
                     std::string* err = nullptr);

  // Copy a captured intermediate stage ("patch_embed", "after_pos", "block_0", "block_26") to host FP32.
  bool copy_stage_f32(const std::string& stage_name,
                      std::vector<float>& out,
                      cudaStream_t stream = nullptr,
                      std::string* err = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace yskn_q4
