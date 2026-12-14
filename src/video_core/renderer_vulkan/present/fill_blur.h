// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <vector>

#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;

// The background fill's blur pipeline. Renders the emulated image into a
// small target through a downsample chain plus gaussian passes, then
// temporally blends the result with the previous frame's, so the fill
// drifts instead of tracking the scene. WindowAdaptPass draws the returned
// image view in the margins for the Blur (strength > 0) and Edge modes.
//
// Quality tiers (Settings::BackgroundFillQuality, passed as its value):
//   Fast     — one downsample to 1/8 with a gaussian in source space.
//   Balanced — halving chain through 1/2, 1/4, 1/8, then separable
//              gaussian passes at 1/8 with sigma 6 * strength.
//   Quality  — halving chain through 1/2, 1/4, then separable gaussian
//              passes at 1/4 with sigma 8 * strength.
// The tiers differ by base resolution, not kernel quality: both gaussian
// tiers run the same true-gaussian kernel, so strength scales the same
// way in each.
class FillBlur final {
public:
    explicit FillBlur(const Device& device, MemoryAllocator& memory_allocator);
    ~FillBlur();

    // Runs the blur chain + temporal blend for this frame and returns the
    // smoothed image view. content_extent is the emulated image's size in
    // window pixels (it sizes the targets). strength is the blur radius in
    // source texels for Fast, the gaussian strength scale otherwise. alpha
    // is the weight of the new frame in the temporal blend (1 = no
    // smoothing). History is dropped whenever the targets are recreated;
    // call InvalidateHistory after a gap.
    VkImageView Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                     VkImage source_image, VkImageView source_image_view,
                     VkExtent2D content_extent, const Common::Rectangle<f32>& crop_rect,
                     f32 strength, f32 alpha, u32 quality);

    void InvalidateHistory() {
        history_valid = false;
    }

private:
    void CreateTargets(const Device& device, Scheduler& scheduler, VkExtent2D content_extent,
                       u32 quality);
    void UpdateSourceDescriptorSet(const Device& device, VkImageView source_image_view,
                                   size_t image_index);
    void UpdateChainDescriptorSets(const Device& device);
    void UpdateBlendDescriptorSets(const Device& device);

    MemoryAllocator& memory_allocator;

    static constexpr VkFormat FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
    static constexpr size_t MAX_IMAGE_INDEX = 8;
    static constexpr size_t MAX_CHAIN_LEVELS = 3;

    vk::Sampler sampler;
    vk::ShaderModule vertex_shader;
    vk::ShaderModule down_shader;
    vk::ShaderModule gauss_shader;
    vk::ShaderModule blend_shader;
    vk::RenderPass render_pass;
    vk::DescriptorSetLayout single_layout;
    vk::DescriptorSetLayout blend_layout;
    vk::PipelineLayout down_pipeline_layout;
    vk::PipelineLayout gauss_pipeline_layout;
    vk::PipelineLayout blend_pipeline_layout;
    vk::Pipeline down_pipeline;
    vk::Pipeline gauss_pipeline;
    vk::Pipeline blend_pipeline;
    vk::DescriptorPool descriptor_pool;
    vk::DescriptorSets source_sets;
    vk::DescriptorSets chain_sets;
    vk::DescriptorSets scratch_sets;
    vk::DescriptorSets blend_sets;

    struct Target {
        vk::Image image;
        vk::ImageView view;
        vk::Framebuffer framebuffer;
        VkExtent2D extent{};
    };
    std::vector<Target> chain;
    // Ping-pong partner for the base chain target during the gaussian
    // passes, at the base extent. Unused by the Fast tier.
    Target scratch_target;
    std::array<Target, 2> history_targets;
    VkExtent2D config_content{};
    u32 config_quality = 0xFFFFFFFFu;
    size_t history_index = 0;
    bool history_valid = false;
    std::uint64_t used_tick = 0;
};

} // namespace Vulkan
