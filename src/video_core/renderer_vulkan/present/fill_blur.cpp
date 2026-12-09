// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <vector>

#include "common/common_types.h"
#include "video_core/host_shaders/present_fill_blend_frag_spv.h"
#include "video_core/host_shaders/present_fill_down_frag_spv.h"
#include "video_core/host_shaders/present_fill_vert_spv.h"
#include "video_core/renderer_vulkan/present/fill_blur.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan {

namespace {

struct DownPushConstants {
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

FillBlur::FillBlur(const Device& device, MemoryAllocator& memory_allocator_)
    : memory_allocator{memory_allocator_} {
    sampler = CreateBilinearSampler(device);
    vertex_shader = BuildShader(device, PRESENT_FILL_VERT_SPV);
    down_shader = BuildShader(device, PRESENT_FILL_DOWN_FRAG_SPV);
    blend_shader = BuildShader(device, PRESENT_FILL_BLEND_FRAG_SPV);
    render_pass = CreateWrappedRenderPass(device, FORMAT);
    single_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
    blend_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
    down_pipeline_layout = CreateLayout(device, single_layout, sizeof(DownPushConstants));
    blend_pipeline_layout = CreateLayout(device, blend_layout, sizeof(BlendPushConstants));
    down_pipeline = CreateWrappedPipeline(device, render_pass, down_pipeline_layout,
                                          std::tie(vertex_shader, down_shader));
    blend_pipeline = CreateWrappedPipeline(device, render_pass, blend_pipeline_layout,
                                           std::tie(vertex_shader, blend_shader));
    descriptor_pool = CreateWrappedDescriptorPool(
        device, MAX_IMAGE_INDEX + 4, MAX_IMAGE_INDEX + 2);
    const std::vector down_layouts(MAX_IMAGE_INDEX, *single_layout);
    down_sets = CreateWrappedDescriptorSets(descriptor_pool, down_layouts);
    const std::vector blend_layouts(2, *blend_layout);
    blend_sets = CreateWrappedDescriptorSets(descriptor_pool, blend_layouts);
}

FillBlur::~FillBlur() = default;

void FillBlur::CreateTargets(const Device& device, Scheduler& scheduler,
                             VkExtent2D content_extent) {
    scheduler.Wait(used_tick);
    target_extent = {
        .width = std::max(1u, content_extent.width / 8),
        .height = std::max(1u, content_extent.height / 8),
    };
    const auto make_target = [&]() {
        Target target;
        target.image = CreateWrappedImage(memory_allocator, target_extent, FORMAT);
        target.view = CreateWrappedImageView(device, target.image, FORMAT);
        target.framebuffer =
            CreateWrappedFramebuffer(device, render_pass, target.view, target_extent);
        return target;
    };
    down_target = make_target();
    history_targets = {make_target(), make_target()};
    history_valid = false;
    UpdateBlendDescriptorSets(device);
}

void FillBlur::UpdateDownDescriptorSet(const Device& device, VkImageView source_image_view,
                                       size_t image_index) {
    std::vector<VkDescriptorImageInfo> image_infos;
    const std::vector updates{CreateWriteDescriptorSet(
        image_infos, *sampler, source_image_view, down_sets[image_index % MAX_IMAGE_INDEX], 0)};
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FillBlur::UpdateBlendDescriptorSets(const Device& device) {
    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(4);
    std::vector<VkWriteDescriptorSet> updates;
    for (size_t i = 0; i < 2; i++) {
        updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler, *down_target.view,
                                                   blend_sets[i], 0));
        updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler,
                                                   *history_targets[i].view, blend_sets[i], 1));
    }
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

VkImageView FillBlur::Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                           VkImage source_image, VkImageView source_image_view,
                           VkExtent2D content_extent,
                           const Common::Rectangle<f32>& crop_rect, f32 radius_texels,
                           f32 alpha) {
    if (target_extent.width != std::max(1u, content_extent.width / 8) ||
        target_extent.height != std::max(1u, content_extent.height / 8)) {
        CreateTargets(device, scheduler, content_extent);
    }
    UpdateDownDescriptorSet(device, source_image_view, image_index);

    const size_t read_index = history_index;
    const size_t write_index = history_index ^ 1;
    const DownPushConstants down_push{
        .crop_rect = {crop_rect.left, crop_rect.top, crop_rect.right, crop_rect.bottom},
        .params = {radius_texels, 0.0f, 0.0f, 0.0f},
    };
    const BlendPushConstants blend_push{
        .params = {history_valid ? alpha : 1.0f, 0.0f, 0.0f, 0.0f},
    };

    const VkRenderPass pass = *render_pass;
    const VkExtent2D extent = target_extent;
    const VkFramebuffer down_framebuffer = *down_target.framebuffer;
    const VkFramebuffer write_framebuffer = *history_targets[write_index].framebuffer;
    const VkPipeline down_pipe = *down_pipeline;
    const VkPipeline blend_pipe = *blend_pipeline;
    const VkPipelineLayout down_layout = *down_pipeline_layout;
    const VkPipelineLayout blend_layout_handle = *blend_pipeline_layout;
    const VkDescriptorSet down_set = down_sets[image_index % MAX_IMAGE_INDEX];
    const VkDescriptorSet blend_set = blend_sets[read_index];
    const VkImage down_image = *down_target.image;
    const VkImage history_image = *history_targets[write_index].image;

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        TransitionImageLayout(cmdbuf, source_image, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImageLayout(cmdbuf, down_image, VK_IMAGE_LAYOUT_GENERAL);
        BeginRenderPass(cmdbuf, pass, down_framebuffer, extent);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, down_pipe);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, down_layout, 0, down_set,
                                  {});
        cmdbuf.PushConstants(down_layout, VK_SHADER_STAGE_FRAGMENT_BIT, down_push);
        cmdbuf.Draw(4, 1, 0, 0);
        cmdbuf.EndRenderPass();

        TransitionImageLayout(cmdbuf, history_image, VK_IMAGE_LAYOUT_GENERAL);
        BeginRenderPass(cmdbuf, pass, write_framebuffer, extent);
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
