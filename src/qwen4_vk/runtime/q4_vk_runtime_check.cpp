// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Step-0 Vulkan Runtime & Frozen Primitives Smoke Test (`q4_vk_runtime_check`).
// Verifies Honeykrisp M2 Max capabilities, Arena 256/512 MiB pages + alloc_bytes accounting,
// HostCoherent UMA zero-copy, VK_KHR_synchronization2 CommandBatch, and bit-exact GPU execution
// of `vk_common.glsl` + `trig.glsl` (`smoke_common.comp`).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "q4_vk_types.hpp"

namespace {

float host_kvx_sign(uint32_t d) {
  uint32_t x = d + 1u;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return (x & 1u) ? -1.0f : 1.0f;
}

int32_t host_dot_packed_4x8(uint32_t a, uint32_t b) {
  int32_t acc = 0;
  for (int i = 0; i < 4; ++i) {
    const int8_t sa = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
    const int8_t sb = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
    acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
  }
  return acc;
}

struct SmokePush {
  uint32_t n_elem;
  float test_angle;
};

}  // namespace

int main(int argc, char** argv) {
  bool want_val = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--validation") == 0) want_val = true;
  }

  if (want_val && !yskn_vk::rt::Context::validation_layer_available()) {
    std::fprintf(stderr, "[q4_vk_runtime_check] VK_LAYER_KHRONOS_validation not installed; skipping (rc=77)\n");
    return 77;
  }

  try {
    yskn_vk::rt::ContextOptions opt{};
    opt.validation = want_val ? 1 : 0;
    auto ctx = yskn_vk::rt::Context::create(opt);
    const auto& caps = ctx->caps();

    const char* hk_sysmem = std::getenv("HK_SYSMEM");
    std::printf("=== q4_vk_runtime_check ===\n");
    std::printf("HK_SYSMEM = %s\n", (hk_sysmem && *hk_sysmem) ? hk_sysmem : "(unset)");
    std::printf("device_local_heap_bytes = %llu (%.2f GiB)\n",
                static_cast<unsigned long long>(caps.device_local_heap_bytes),
                static_cast<double>(caps.device_local_heap_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::printf("%s", ctx->describe().c_str());

    auto require = [](bool cond, const char* msg) {
      if (!cond) throw std::runtime_error(std::string("CHECK FAILED: ") + msg);
    };

    // 1. Hardware/driver feature assertions
    require(caps.subgroup_size == 32, "subgroupSize must be 32");
    require(caps.shader_int64, "shaderInt64 must be supported");
    require(caps.shader_integer_dot_product, "shaderIntegerDotProduct (dotPacked4x8EXT) must be supported");
    require(caps.synchronization2, "VK_KHR_synchronization2 (Vulkan 1.3 core) must be supported");
    require(caps.max_compute_shared_memory >= 32768, "maxComputeSharedMemorySize must be >= 32768 B");
    require(caps.max_storage_buffer_range >= 2147483647ull, "maxStorageBufferRange must be >= 2 GiB - 1");

    // 2. Arena 256 MiB / 512 MiB page allocation & accurate alloc_bytes accounting
    require(ctx->allocated_device_bytes() == 0, "initial allocated_device_bytes == 0");
    {
      yskn_vk::rt::Arena a256(*ctx, yskn_vk::rt::kArenaPage256MiB, "test_arena_256");
      auto s1 = a256.alloc(1024);
      auto s2 = a256.alloc(4096);
      require(s1.valid() && s2.valid(), "arena 256MiB slices valid");
      require(a256.pages() == 1, "arena 256MiB uses 1 page");
      require(a256.allocated_bytes() == 5120, "arena 256MiB allocated_bytes == 5120");
      require(a256.alloc_bytes() >= yskn_vk::rt::kArenaPage256MiB, "arena 256MiB physical alloc_bytes >= 256 MiB");
      require(ctx->allocated_device_bytes() == a256.alloc_bytes(), "ctx tracks exact 256 MiB alloc_bytes");

      yskn_vk::rt::Arena a512(*ctx, yskn_vk::rt::kArenaPage512MiB, "test_arena_512");
      auto s3 = a512.alloc(8192);
      require(s3.valid() && a512.pages() == 1, "arena 512MiB page valid");
      require(a512.alloc_bytes() >= yskn_vk::rt::kArenaPage512MiB, "arena 512MiB physical alloc_bytes >= 512 MiB");
      require(ctx->allocated_device_bytes() == a256.alloc_bytes() + a512.alloc_bytes(),
              "ctx tracks exact combined 768 MiB alloc_bytes");
      a512.reset();
      require(a512.allocated_bytes() == 0 && a512.pages() == 1, "arena reset preserves page");
      a512.clear();
      require(a512.pages() == 0 && a512.alloc_bytes() == 0, "arena clear releases VkDeviceMemory");
      require(ctx->allocated_device_bytes() == a256.alloc_bytes(), "ctx decrements freed 512 MiB");
    }
    require(ctx->allocated_device_bytes() == 0, "all arena VkDeviceMemory freed cleanly");

    // 3. Dispatch smoke_common.comp exercising vk_common.glsl + trig.glsl
    yskn_vk::rt::PipelineSet ps(*ctx);
    yskn_vk::rt::Transfer xfer(*ctx, 4ull << 20);
    yskn_vk::rt::CommandBatch cb(*ctx, /*timestamps=*/true);
    require(cb.uses_sync2(), "CommandBatch uses VK_KHR_synchronization2");

    const auto& pipe = ps.embedded("shaders/smoke_common", 4, sizeof(SmokePush));

    yskn_vk::rt::Arena dev_arena(*ctx, 1ull << 20, "smoke_dev", yskn_vk::rt::MemKind::Device);
    yskn_vk::rt::Arena host_arena(*ctx, 1ull << 20, "smoke_host", yskn_vk::rt::MemKind::HostCoherent);

    auto sl_in_f32 = host_arena.alloc(256 * sizeof(float));
    auto sl_in_u32 = dev_arena.alloc(16 * sizeof(uint32_t));
    auto sl_out_f32 = dev_arena.alloc(2048 * sizeof(float));
    auto sl_out_u32 = dev_arena.alloc(1024 * sizeof(uint32_t));

    // Populate HostCoherent input directly (testing UMA zero-copy path)
    std::vector<float> h_in_f32(256);
    for (int i = 0; i < 256; ++i) {
      // Include subnormals, ties, saturation, negative, zero, and general floats
      if (i == 0) h_in_f32[i] = 0.0f;
      else if (i == 1) h_in_f32[i] = -0.0f;
      else if (i == 2) h_in_f32[i] = 448.0f;
      else if (i == 3) h_in_f32[i] = 1000.0f;
      else if (i == 4) h_in_f32[i] = -500.0f;
      else if (i == 5) h_in_f32[i] = 1.0f / 512.0f;
      else if (i == 6) h_in_f32[i] = 1.0f / 2048.0f;
      else if (i == 7) h_in_f32[i] = 1.0f / 64.0f;
      else h_in_f32[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.5f;
    }
    std::memcpy(sl_in_f32.mapped(), h_in_f32.data(), h_in_f32.size() * sizeof(float));
    sl_in_f32.buffer->flush(sl_in_f32.offset, sl_in_f32.size);

    std::vector<uint32_t> h_in_u32(16);
    for (int i = 0; i < 16; ++i) {
      h_in_u32[i] = 0x13579BDFu ^ (static_cast<uint32_t>(i + 1) * 0x05030201u);
    }
    xfer.upload(sl_in_u32, h_in_u32.data(), h_in_u32.size() * sizeof(uint32_t));

    SmokePush push{256u, 1000000.0f};
    cb.begin();
    cb.barrier_host_to_compute();
    cb.dispatch(pipe, {sl_in_f32.view(), sl_in_u32.view(), sl_out_f32.view(), sl_out_u32.view()},
                &push, sizeof(push), 1, 1, 1);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> h_out_f32(2048, 0.0f);
    std::vector<uint32_t> h_out_u32(1024, 0u);
    xfer.download(sl_out_f32, h_out_f32.data(), h_out_f32.size() * sizeof(float));
    xfer.download(sl_out_u32, h_out_u32.data(), h_out_u32.size() * sizeof(uint32_t));

    // Verify BF16 bit-exactness
    for (int i = 0; i < 256; ++i) {
      const uint16_t exp_b16 = yskn_q4_vk::q4_vk_f32_to_bf16(h_in_f32[i]);
      const float exp_f = yskn_q4_vk::q4_vk_bf16_to_f32(exp_b16);
      if (h_out_u32[i] != exp_b16 || std::memcmp(&h_out_f32[i], &exp_f, 4) != 0) {
        throw std::runtime_error("BF16 mismatch at i=" + std::to_string(i));
      }
    }

    // Verify OCP FP8 E4M3FN encode & full 256-code decode bit-exactness
    for (int i = 0; i < 256; ++i) {
      const uint8_t exp_e8 = yskn_q4_vk::q4_vk_f32_to_e4m3(h_in_f32[i]);
      if (h_out_u32[256 + i] != exp_e8) {
        throw std::runtime_error("E4M3 encode mismatch at i=" + std::to_string(i) +
                                 " got=" + std::to_string(h_out_u32[256 + i]) +
                                 " exp=" + std::to_string(exp_e8));
      }
      const float exp_dec = yskn_q4_vk::q4_vk_e4m3_to_f32(static_cast<uint8_t>(i));
      if (std::memcmp(&h_out_f32[256 + i], &exp_dec, 4) != 0) {
        throw std::runtime_error("E4M3 decode mismatch at code=" + std::to_string(i));
      }
    }

    // Verify q4_kvx_sign & wfwht256 roundtrip
    float max_err_256 = 0.0f;
    for (int i = 0; i < 256; ++i) {
      if (h_out_f32[512 + i] != host_kvx_sign(static_cast<uint32_t>(i))) {
        throw std::runtime_error("q4_kvx_sign mismatch at d=" + std::to_string(i));
      }
      max_err_256 = std::max(max_err_256, std::fabs(h_out_f32[768 + i] - h_in_f32[i]));
    }
    require(max_err_256 < 1e-4f, "wfwht256 forward+inverse roundtrip error < 1e-4");

    // Verify in-subgroup 0-SMEM wfwht512 roundtrip
    float max_err_512 = 0.0f;
    for (int i = 0; i < 512; ++i) {
      max_err_512 = std::max(max_err_512, std::fabs(h_out_f32[1024 + i] - h_in_f32[i & 255]));
    }
    require(max_err_512 < 1e-4f, "wfwht512 forward+inverse roundtrip error < 1e-4");

    // Verify subgroup size, reductions, dotPacked4x8EXT, and trig.glsl
    require(h_out_u32[512] == 32u, "shader gl_SubgroupSize == 32");
    int32_t exp_dp32 = 0;
    for (int k = 0; k < 8; ++k) exp_dp32 += host_dot_packed_4x8(h_in_u32[k], h_in_u32[8 + k]);
    const int32_t got_dp32 = static_cast<int32_t>(h_out_u32[513]);
    require(got_dp32 == exp_dp32, "dotPacked4x8EXT exact int32 dot product match");
    require(std::fabs(h_out_f32[1536] - 528.0f) < 1e-5f, "subgroupAdd(1..32) == 528.0");
    require(std::fabs(h_out_f32[1537] - 32.0f) < 1e-5f, "subgroupMax(1..32) == 32.0");

    const double err_sin_small = std::fabs(double(h_out_f32[1538]) - std::sin(0.75));
    const double err_cos_small = std::fabs(double(h_out_f32[1539]) - std::cos(0.75));
    const double err_sin_big = std::fabs(double(h_out_f32[1540]) - std::sin(1000000.0));
    const double err_cos_big = std::fabs(double(h_out_f32[1541]) - std::cos(1000000.0));
    require(err_sin_small < 1e-6 && err_cos_small < 1e-6, "trig.glsl small angle accuracy < 1e-6");
    require(err_sin_big < 1e-5 && err_cos_big < 1e-5, "trig.glsl 1M-angle accuracy < 1e-5");

    require(ctx->validation_errors() == 0, "0 Vulkan validation errors");

    std::printf(
        "PASS q4_vk_runtime_check: device='%s' subgroup=32 dot4x8_accel=%d sync2=%d "
        "heap=%.2fGiB wfwht256_err=%.2e wfwht512_err=%.2e dp32=%d trig1M_err=(%.2e,%.2e) "
        "gpu_ms=%.3f validation_errors=%u\n",
        caps.device_name.c_str(),
        caps.dot4x8_packed_signed_accelerated ? 1 : 0,
        cb.uses_sync2() ? 1 : 0,
        static_cast<double>(caps.device_local_heap_bytes) / (1024.0 * 1024.0 * 1024.0),
        double(max_err_256), double(max_err_512), got_dp32,
        err_sin_big, err_cos_big, cb.last_gpu_ms(), ctx->validation_errors());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL q4_vk_runtime_check: %s\n", ex.what());
    return 1;
  }
}
