// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <vector>

#include "video_core/host_shaders/present_fill_average_frag_spv.h"
#include "video_core/host_shaders/present_fill_blend_frag_spv.h"
#include "video_core/host_shaders/present_fill_vert_spv.h"
#include "video_core/renderer_vulkan/present/fill_colour.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

import common;
import common.types;

namespace Vulkan {

namespace {

struct AveragePushConstants {
    std::array<f32, 4> crop_rect;
    std::array<f32, 4> params;
};

struct BlendPushConstants {
    std::array<f32, 4> params;
};

vk::PipelineLayout CreateLayout(const Device& device, vk::DescriptorSetLayout& set_layout,
                                size_t push_size) {
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = static_cast<u32>(push_size),
    };
    return device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
}

} // namespace

FillColour::FillColour(const Device& device, MemoryAllocator& memory_allocator_)
    : memory_allocator{memory_allocator_} {
    sampler = CreateFillSampler(device);
    vertex_shader = BuildShader(device, PRESENT_FILL_VERT_SPV);
    average_shader = BuildShader(device, PRESENT_FILL_AVERAGE_FRAG_SPV);
    blend_shader = BuildShader(device, PRESENT_FILL_BLEND_FRAG_SPV);
    render_pass = CreateWrappedRenderPass(device, FORMAT);
    single_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
    blend_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
    average_pipeline_layout = CreateLayout(device, single_layout, sizeof(AveragePushConstants));
    blend_pipeline_layout = CreateLayout(device, blend_layout, sizeof(BlendPushConstants));
    average_pipeline = CreateWrappedPipeline(device, render_pass, average_pipeline_layout,
                                             std::tie(vertex_shader, average_shader));
    blend_pipeline = CreateWrappedPipeline(device, render_pass, blend_pipeline_layout,
                                           std::tie(vertex_shader, blend_shader));
    descriptor_pool =
        CreateWrappedDescriptorPool(device, MAX_IMAGE_INDEX + 4, MAX_IMAGE_INDEX + 2);
    const std::vector source_layouts(MAX_IMAGE_INDEX, *single_layout);
    source_sets = CreateWrappedDescriptorSets(descriptor_pool, source_layouts);
    const std::vector blend_layouts(2, *blend_layout);
    blend_sets = CreateWrappedDescriptorSets(descriptor_pool, blend_layouts);
}

FillColour::~FillColour() = default;

void FillColour::CreateTargets(const Device& device, Scheduler& scheduler) {
    scheduler.Wait(used_tick);
    const auto make_target = [&]() {
        Target target;
        target.extent = TARGET_EXTENT;
        target.image = CreateWrappedImage(memory_allocator, target.extent, FORMAT);
        target.view = CreateWrappedImageView(device, target.image, FORMAT);
        target.framebuffer =
            CreateWrappedFramebuffer(device, render_pass, target.view, target.extent);
        return target;
    };
    average_target = make_target();
    history_targets = {make_target(), make_target()};
    targets_created = true;
    history_valid = false;
    UpdateBlendDescriptorSets(device);
}

void FillColour::UpdateSourceDescriptorSet(const Device& device, VkImageView source_image_view,
                                           size_t image_index) {
    std::vector<VkDescriptorImageInfo> image_infos;
    const std::vector updates{CreateWriteDescriptorSet(
        image_infos, *sampler, source_image_view, source_sets[image_index % MAX_IMAGE_INDEX], 0)};
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FillColour::UpdateBlendDescriptorSets(const Device& device) {
    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(4);
    std::vector<VkWriteDescriptorSet> updates;
    for (size_t i = 0; i < 2; i++) {
        updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler, *average_target.view,
                                                   blend_sets[i], 0));
        updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler,
                                                   *history_targets[i].view, blend_sets[i], 1));
    }
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

VkImageView FillColour::Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                             VkImage source_image, VkImageView source_image_view,
                             const Common::Rectangle<f32>& crop_rect, f32 strip_fraction,
                             f32 alpha) {
    if (!targets_created) {
        CreateTargets(device, scheduler);
    }
    UpdateSourceDescriptorSet(device, source_image_view, image_index);

    const size_t read_index = history_index;
    const size_t write_index = history_index ^ 1;
    const AveragePushConstants average_push{
        .crop_rect = {crop_rect.left, crop_rect.top, crop_rect.right, crop_rect.bottom},
        .params = {strip_fraction, 0.0f, 0.0f, 0.0f},
    };
    const BlendPushConstants blend_push{
        .params = {history_valid ? alpha : 1.0f, 0.0f, 0.0f, 0.0f},
    };

    // Snapshot everything the recorded commands need.
    const VkRenderPass pass = *render_pass;
    const VkPipeline average_pipe = *average_pipeline;
    const VkPipeline blend_pipe = *blend_pipeline;
    const VkPipelineLayout average_layout = *average_pipeline_layout;
    const VkPipelineLayout blend_layout_handle = *blend_pipeline_layout;
    const VkDescriptorSet source_set = source_sets[image_index % MAX_IMAGE_INDEX];
    const VkDescriptorSet blend_set = blend_sets[read_index];
    const VkFramebuffer average_framebuffer = *average_target.framebuffer;
    const VkFramebuffer write_framebuffer = *history_targets[write_index].framebuffer;
    const VkImage source_handle = source_image;

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        TransitionImageLayout(cmdbuf, source_handle, VK_IMAGE_LAYOUT_GENERAL);
        BeginRenderPass(cmdbuf, pass, average_framebuffer, TARGET_EXTENT);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, average_pipe);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, average_layout, 0, source_set,
                                  {});
        cmdbuf.PushConstants(average_layout, VK_SHADER_STAGE_FRAGMENT_BIT, average_push);
        cmdbuf.Draw(4, 1, 0, 0);
        cmdbuf.EndRenderPass();
        BeginRenderPass(cmdbuf, pass, write_framebuffer, TARGET_EXTENT);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, blend_pipe);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, blend_layout_handle, 0,
                                  blend_set, {});
        cmdbuf.PushConstants(blend_layout_handle, VK_SHADER_STAGE_FRAGMENT_BIT, blend_push);
        cmdbuf.Draw(4, 1, 0, 0);
        cmdbuf.EndRenderPass();
    });

    history_index = write_index;
    history_valid = true;
    used_tick = scheduler.CurrentTick();
    return *history_targets[write_index].view;
}

} // namespace Vulkan
