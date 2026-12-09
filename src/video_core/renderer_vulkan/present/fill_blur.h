// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>

#include "common/math_util.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;

// The background fill's blur pipeline: downsamples the emulated image into a
// small target with a gaussian blur in source space (present_fill_down), then
// temporally blends the result with the previous frame's (present_fill_blend)
// so the fill drifts instead of tracking the scene. WindowAdaptPass draws the
// returned image view in the margins for the Ambient and Blur Fill modes.
class FillBlur final {
public:
    explicit FillBlur(const Device& device, MemoryAllocator& memory_allocator);
    ~FillBlur();

    // Runs the downsample + temporal blend for this frame and returns the
    // smoothed image view. content_extent is the emulated image's size in
    // window pixels (it sizes the low-resolution targets). radius_texels is
    // the blur radius in source texels. alpha is the weight of the new frame
    // in the temporal blend (1 = no smoothing). History is dropped whenever
    // the targets are recreated; call InvalidateHistory after a gap.
    VkImageView Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                     VkImage source_image, VkImageView source_image_view,
                     VkExtent2D content_extent, const Common::Rectangle<f32>& crop_rect,
                     f32 radius_texels, f32 alpha);

    void InvalidateHistory() {
        history_valid = false;
    }

private:
    void CreateTargets(const Device& device, Scheduler& scheduler, VkExtent2D content_extent);
    void UpdateDownDescriptorSet(const Device& device, VkImageView source_image_view,
                                 size_t image_index);
    void UpdateBlendDescriptorSets(const Device& device);

    MemoryAllocator& memory_allocator;

    static constexpr VkFormat FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
    static constexpr size_t MAX_IMAGE_INDEX = 8;

    vk::Sampler sampler;
    vk::ShaderModule vertex_shader;
    vk::ShaderModule down_shader;
    vk::ShaderModule blend_shader;
    vk::RenderPass render_pass;
    vk::DescriptorSetLayout single_layout;
    vk::DescriptorSetLayout blend_layout;
    vk::PipelineLayout down_pipeline_layout;
    vk::PipelineLayout blend_pipeline_layout;
    vk::Pipeline down_pipeline;
    vk::Pipeline blend_pipeline;
    vk::DescriptorPool descriptor_pool;
    vk::DescriptorSets down_sets;
    vk::DescriptorSets blend_sets;

    struct Target {
        vk::Image image;
        vk::ImageView view;
        vk::Framebuffer framebuffer;
    };
    Target down_target;
    std::array<Target, 2> history_targets;
    VkExtent2D target_extent{};
    size_t history_index = 0;
    bool history_valid = false;
    std::uint64_t used_tick = 0;
};

} // namespace Vulkan
