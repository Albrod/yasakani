// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Qwen4 Vulkan runtime: compute pipelines, embedded SPIR-V, synchronization2 CommandBatch.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "buffers.hpp"

namespace yskn_vk::rt {

struct ExecutionCounters {
  uint64_t submissions = 0, fence_waits = 0, dispatches = 0;
  uint64_t readbacks = 0, readback_bytes = 0, uploads = 0, upload_bytes = 0;
  double record_ms = 0, submit_wait_ms = 0;
  double gpu_ms = 0;
  double trace_ms = 0;
};
ExecutionCounters& execution_counters();

// SPIR-V compiled into the binary. The table is defined by a generated translation unit (embed_spv.cmake);
// each CMake target links exactly one table.
struct EmbeddedShader {
  const char* name;
  const uint32_t* words;
  size_t word_count;
};
const EmbeddedShader* embedded_shader_table(size_t* count);
const EmbeddedShader* find_embedded_shader(const std::string& name);

struct SpirvInfo {
  std::array<uint32_t, 3> local_size{0, 0, 0};
  uint32_t binding_count = 0;  // highest declared binding + 1
  bool only_set_zero = true;
};
SpirvInfo reflect_spirv(const uint32_t* words, size_t word_count);

// One compute pipeline over one descriptor set (set 0) of n_bindings storage buffers plus
// push constants at offset 0 (<= kMaxPushBytes).
class Pipeline {
 public:
  Pipeline(Context& ctx, const std::string& name, const uint32_t* spirv, size_t word_count,
           uint32_t n_bindings, uint32_t push_bytes);
  ~Pipeline();
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;

  const std::string& name() const { return name_; }
  uint32_t n_bindings() const { return n_bindings_; }
  uint32_t push_bytes() const { return push_bytes_; }
  const std::array<uint32_t, 3>& local_size() const { return info_.local_size; }
  VkPipeline handle() const { return pipeline_; }
  VkPipelineLayout layout() const { return layout_; }
  VkDescriptorSetLayout set_layout() const { return set_layout_; }

 private:
  Context& ctx_;
  std::string name_;
  uint32_t n_bindings_, push_bytes_;
  SpirvInfo info_;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkShaderModule module_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
};

// Creates each pipeline once. Asking again with a different binding count or push size is an error.
class PipelineSet {
 public:
  explicit PipelineSet(Context& ctx) : ctx_(ctx) {}
  const Pipeline& embedded(const std::string& name, uint32_t n_bindings, uint32_t push_bytes);
  const Pipeline& file(const std::string& path, uint32_t n_bindings, uint32_t push_bytes);
  static bool has_embedded(const std::string& name) { return find_embedded_shader(name) != nullptr; }
  size_t size() const { return pipelines_.size(); }

 private:
  Context& ctx_;
  std::map<std::string, std::unique_ptr<Pipeline>> pipelines_;
};

std::vector<uint32_t> read_spirv_file(const std::string& path);

// Records commands for one submission using VK_KHR_synchronization2 (Vulkan 1.3 core vkCmdPipelineBarrier2).
// begin() ... dispatch/barrier/fill/copy ... submit_and_wait().
class CommandBatch {
 public:
  explicit CommandBatch(Context& ctx, bool timestamps = false);
  ~CommandBatch();
  CommandBatch(const CommandBatch&) = delete;
  CommandBatch& operator=(const CommandBatch&) = delete;

  void begin();
  void profile_stage(const char* name) { profile_stage_ = name; }
  bool recording() const { return recording_; }

  void dispatch(const Pipeline& p, const View* views, size_t n_views, const void* push, uint32_t push_bytes,
                uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
  void dispatch(const Pipeline& p, const std::vector<View>& views, const void* push, uint32_t push_bytes,
                uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    dispatch(p, views.data(), views.size(), push, push_bytes, gx, gy, gz);
  }
  void dispatch(const Pipeline& p, std::initializer_list<View> views, const void* push, uint32_t push_bytes,
                uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    dispatch(p, views.begin(), views.size(), push, push_bytes, gx, gy, gz);
  }

  void barrier_compute_to_compute();
  void barrier_transfer_to_compute();
  void barrier_compute_to_transfer();
  void barrier_transfer_to_transfer();
  void barrier_compute_to_host();
  void barrier_transfer_to_host();
  void barrier_host_to_compute();
  void barrier_host_to_transfer();
  void barrier_full();

  void fill(const Slice& dst, uint32_t value);
  void fill(const Slice& dst, VkDeviceSize off, VkDeviceSize bytes, uint32_t value);
  void copy(const Slice& src, const Slice& dst, VkDeviceSize bytes);
  void copy(const Slice& src, VkDeviceSize src_off, const Slice& dst, VkDeviceSize dst_off, VkDeviceSize bytes);

  void submit_and_wait(uint64_t timeout_ns = 120ull * 1000000000ull);
  void flush_and_rebegin(uint64_t timeout_ns = 120ull * 1000000000ull);

  uint32_t dispatch_count() const { return dispatches_; }
  uint32_t submissions() const { return submissions_; }
  size_t descriptor_pools() const { return desc_pools_.size(); }
  bool timing_available() const { return timestamps_; }
  double last_gpu_ms() const { return gpu_ms_; }
  bool uses_sync2() const { return use_sync2_; }

 private:
  void memory_barrier2(VkPipelineStageFlags2 src_stage, VkPipelineStageFlags2 dst_stage,
                       VkAccessFlags2 src_access, VkAccessFlags2 dst_access);
  void memory_barrier2_unchecked(VkPipelineStageFlags2 src_stage, VkPipelineStageFlags2 dst_stage,
                                 VkAccessFlags2 src_access, VkAccessFlags2 dst_access);
  VkDescriptorSet allocate_set(VkDescriptorSetLayout layout);
  void require_recording(const char* op) const;

  Context& ctx_;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cb_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  VkQueryPool queries_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorPool> desc_pools_;
  size_t desc_cursor_ = 0;
  uint32_t desc_used_ = 0;
  bool recording_ = false;
  bool use_sync2_ = false;
  bool timestamps_ = false;
  bool kernel_trace_ = false;
  uint32_t query_capacity_ = 2;
  struct KernelSample {
    std::string name, stage;
    std::array<uint32_t, 3> groups;
    std::array<uint32_t, 8> push{};
    uint32_t push_words = 0;
  };
  std::vector<KernelSample> kernel_samples_;
  std::string profile_stage_ = "other";
  uint32_t dispatches_ = 0, submissions_ = 0;
  double gpu_ms_ = 0.0;
  std::chrono::steady_clock::time_point record_begin_;
};

}  // namespace yskn_vk::rt
