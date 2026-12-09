// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>

#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;

// The background fill's colour pipeline. Averages a strip along each edge
// of the emulated image into a 4x1 target — one flat colour per side:
// left, right, top, bottom — then temporally blends the result with the
// previous frame's, so the colour drifts instead of tracking the scene.
// WindowAdaptPass draws the returned image view in the margins for the
// Colour mode; the fill shader picks the texel for the fragment's side.
class FillColour final {
public:
    explicit FillColour(const Device& device, MemoryAllocator& memory_allocator);
    ~FillColour();

    // Runs the average pass + temporal blend for this frame and returns
    // the smoothed 4x1 image view. strip_fraction is the depth of each
    // edge strip as a fraction of the content extent, measured inward
    // from that edge. alpha is the weight of the new frame in the
    // temporal blend (1 = no smoothing). Call InvalidateHistory after a
    // gap.
    VkImageView Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                     VkImage source_image, VkImageView source_image_view,
                     const Common::Rectangle<f32>& crop_rect, f32 strip_fraction, f32 alpha);

    void InvalidateHistory() {
        history_valid = false;
    }

private:
    void CreateTargets(const Device& device, Scheduler& scheduler);
    void UpdateSourceDescriptorSet(const Device& device, VkImageView source_image_view,
                                   size_t image_index);
    void UpdateBlendDescriptorSets(const Device& device);

    MemoryAllocator& memory_allocator;

    static constexpr VkFormat FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
    static constexpr size_t MAX_IMAGE_INDEX = 8;
    static constexpr VkExtent2D TARGET_EXTENT{4, 1};

    vk::Sampler sampler;
    vk::ShaderModule vertex_shader;
    vk::ShaderModule average_shader;
    vk::ShaderModule blend_shader;
    vk::RenderPass render_pass;
    vk::DescriptorSetLayout single_layout;
    vk::DescriptorSetLayout blend_layout;
    vk::PipelineLayout average_pipeline_layout;
    vk::PipelineLayout blend_pipeline_layout;
    vk::Pipeline average_pipeline;
    vk::Pipeline blend_pipeline;
    vk::DescriptorPool descriptor_pool;
    vk::DescriptorSets source_sets;
    vk::DescriptorSets blend_sets;

    struct Target {
        vk::Image image;
        vk::ImageView view;
        vk::Framebuffer framebuffer;
        VkExtent2D extent{};
    };
    Target average_target;
    std::array<Target, 2> history_targets;
    bool targets_created = false;
    size_t history_index = 0;
    bool history_valid = false;
    std::uint64_t used_tick = 0;
};

} // namespace Vulkan
