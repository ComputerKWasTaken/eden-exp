// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <vector>

#include "common/common_types.h"
#include "video_core/host_shaders/present_fill_blend_frag_spv.h"
#include "video_core/host_shaders/present_fill_down_frag_spv.h"
#include "video_core/host_shaders/present_fill_gauss_frag_spv.h"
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

// Chain level divisors per quality tier, shallowest first; the last entry
// is the base resolution the gaussian passes and the history live at. Fast
// is a single gaussian target; Balanced / Quality halve down to the base
// and run their gaussian passes there.
std::vector<u32> ChainDivisors(u32 quality) {
    switch (quality) {
    case 1:
        return {2, 4, 8};
    case 2:
        return {2, 4};
    default:
        return {8};
    }
}

} // namespace

FillBlur::FillBlur(const Device& device, MemoryAllocator& memory_allocator_)
    : memory_allocator{memory_allocator_} {
    sampler = CreateFillSampler(device);
    vertex_shader = BuildShader(device, PRESENT_FILL_VERT_SPV);
    down_shader = BuildShader(device, PRESENT_FILL_DOWN_FRAG_SPV);
    gauss_shader = BuildShader(device, PRESENT_FILL_GAUSS_FRAG_SPV);
    blend_shader = BuildShader(device, PRESENT_FILL_BLEND_FRAG_SPV);
    render_pass = CreateWrappedRenderPass(device, FORMAT);
    single_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
    blend_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
    down_pipeline_layout = CreateLayout(device, single_layout, sizeof(DownPushConstants));
    gauss_pipeline_layout = CreateLayout(device, single_layout, sizeof(DownPushConstants));
    blend_pipeline_layout = CreateLayout(device, blend_layout, sizeof(BlendPushConstants));
    down_pipeline = CreateWrappedPipeline(device, render_pass, down_pipeline_layout,
                                          std::tie(vertex_shader, down_shader));
    gauss_pipeline = CreateWrappedPipeline(device, render_pass, gauss_pipeline_layout,
                                           std::tie(vertex_shader, gauss_shader));
    blend_pipeline = CreateWrappedPipeline(device, render_pass, blend_pipeline_layout,
                                           std::tie(vertex_shader, blend_shader));
    descriptor_pool = CreateWrappedDescriptorPool(
        device, MAX_IMAGE_INDEX + MAX_CHAIN_LEVELS + 5, MAX_IMAGE_INDEX + MAX_CHAIN_LEVELS + 3);
    const std::vector source_layouts(MAX_IMAGE_INDEX, *single_layout);
    source_sets = CreateWrappedDescriptorSets(descriptor_pool, source_layouts);
    const std::vector chain_layouts(MAX_CHAIN_LEVELS, *single_layout);
    chain_sets = CreateWrappedDescriptorSets(descriptor_pool, chain_layouts);
    const std::vector scratch_layouts(1, *single_layout);
    scratch_sets = CreateWrappedDescriptorSets(descriptor_pool, scratch_layouts);
    const std::vector blend_layouts(2, *blend_layout);
    blend_sets = CreateWrappedDescriptorSets(descriptor_pool, blend_layouts);
}

FillBlur::~FillBlur() = default;

void FillBlur::CreateTargets(const Device& device, Scheduler& scheduler,
                             VkExtent2D content_extent, u32 quality) {
    scheduler.Wait(used_tick);
    config_content = content_extent;
    config_quality = quality;
    const auto divisors = ChainDivisors(quality);
    const auto make_target = [&](u32 divisor) {
        Target target;
        target.extent = {
            .width = std::max(1u, content_extent.width / divisor),
            .height = std::max(1u, content_extent.height / divisor),
        };
        target.image = CreateWrappedImage(memory_allocator, target.extent, FORMAT);
        target.view = CreateWrappedImageView(device, target.image, FORMAT);
        target.framebuffer =
            CreateWrappedFramebuffer(device, render_pass, target.view, target.extent);
        return target;
    };
    chain.clear();
    for (const u32 divisor : divisors) {
        chain.push_back(make_target(divisor));
    }
    // The gaussian passes ping-pong between the base chain target and a
    // scratch target at the same extent.
    scratch_target = make_target(divisors.back());
    // History lives at the chain's base resolution.
    history_targets = {make_target(divisors.back()), make_target(divisors.back())};
    history_valid = false;
    UpdateChainDescriptorSets(device);
    UpdateBlendDescriptorSets(device);
}

void FillBlur::UpdateSourceDescriptorSet(const Device& device, VkImageView source_image_view,
                                         size_t image_index) {
    std::vector<VkDescriptorImageInfo> image_infos;
    const std::vector updates{CreateWriteDescriptorSet(
        image_infos, *sampler, source_image_view, source_sets[image_index % MAX_IMAGE_INDEX], 0)};
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FillBlur::UpdateChainDescriptorSets(const Device& device) {
    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(chain.size() + 1);
    std::vector<VkWriteDescriptorSet> updates;
    for (size_t i = 0; i < chain.size(); i++) {
        updates.push_back(
            CreateWriteDescriptorSet(image_infos, *sampler, *chain[i].view, chain_sets[i], 0));
    }
    updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler, *scratch_target.view,
                                               scratch_sets[0], 0));
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FillBlur::UpdateBlendDescriptorSets(const Device& device) {
    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(4);
    std::vector<VkWriteDescriptorSet> updates;
    for (size_t i = 0; i < 2; i++) {
        updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler, *chain.back().view,
                                                   blend_sets[i], 0));
        updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler,
                                                   *history_targets[i].view, blend_sets[i], 1));
    }
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

VkImageView FillBlur::Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                           VkImage source_image, VkImageView source_image_view,
                           VkExtent2D content_extent,
                           const Common::Rectangle<f32>& crop_rect, f32 strength, f32 alpha,
                           u32 quality) {
    if (content_extent.width != config_content.width ||
        content_extent.height != config_content.height || quality != config_quality) {
        CreateTargets(device, scheduler, content_extent, quality);
    }
    UpdateSourceDescriptorSet(device, source_image_view, image_index);

    const size_t read_index = history_index;
    const size_t write_index = history_index ^ 1;
    const BlendPushConstants blend_push{
        .params = {history_valid ? alpha : 1.0f, 0.0f, 0.0f, 0.0f},
    };

    // Snapshot everything the recorded commands need.
    const VkRenderPass pass = *render_pass;
    const VkPipeline down_pipe = *down_pipeline;
    const VkPipeline gauss_pipe = *gauss_pipeline;
    const VkPipeline blend_pipe = *blend_pipeline;
    const VkPipelineLayout down_layout = *down_pipeline_layout;
    const VkPipelineLayout gauss_layout = *gauss_pipeline_layout;
    const VkPipelineLayout blend_layout_handle = *blend_pipeline_layout;
    const VkDescriptorSet source_set = source_sets[image_index % MAX_IMAGE_INDEX];
    const VkDescriptorSet blend_set = blend_sets[read_index];
    const VkFramebuffer write_framebuffer = *history_targets[write_index].framebuffer;
    const VkExtent2D base_extent = chain.back().extent;
    const VkImage source_handle = source_image;

    struct Pass {
        VkPipeline pipeline;
        VkPipelineLayout layout;
        VkDescriptorSet set;
        VkFramebuffer framebuffer;
        VkExtent2D extent;
        DownPushConstants push;
    };
    std::vector<Pass> passes;
    const std::array<f32, 4> crop{crop_rect.left, crop_rect.top, crop_rect.right,
                                  crop_rect.bottom};
    const std::array<f32, 4> full_crop{0.0f, 0.0f, 1.0f, 1.0f};
    if (quality == 0) {
        passes.push_back(Pass{
            .pipeline = down_pipe,
            .layout = down_layout,
            .set = source_set,
            .framebuffer = *chain[0].framebuffer,
            .extent = chain[0].extent,
            .push = {.crop_rect = crop, .params = {strength, 0.0f, 0.0f, 0.0f}},
        });
    } else {
        // Halve down the chain with the down shader: each pass takes the
        // previous level at radius 2.0 input texels, an anti-aliased
        // halving whose kernel overlaps the halved grid densely, so it
        // leaves no sampling gaps. Pass 0 reads the game image through
        // its crop; internal passes read at full crop. Then two separable
        // gaussian passes at the base extent — horizontal into the
        // scratch target, vertical back into the base target — an even
        // count, so the result lands back in the base target the blend
        // reads. Sigma scales with strength (same scale as the old radius
        // multipliers), so perceived blur grows across the slider's whole
        // range instead of saturating once the taps spread out.
        const f32 sigma = (quality == 1 ? 6.0f : 8.0f) * strength;
        passes.push_back(Pass{
            .pipeline = down_pipe,
            .layout = down_layout,
            .set = source_set,
            .framebuffer = *chain[0].framebuffer,
            .extent = chain[0].extent,
            .push = {.crop_rect = crop, .params = {2.0f, 0.0f, 0.0f, 0.0f}},
        });
        for (size_t i = 1; i < chain.size(); i++) {
            passes.push_back(Pass{
                .pipeline = down_pipe,
                .layout = down_layout,
                .set = chain_sets[i - 1],
                .framebuffer = *chain[i].framebuffer,
                .extent = chain[i].extent,
                .push = {.crop_rect = full_crop, .params = {2.0f, 0.0f, 0.0f, 0.0f}},
            });
        }
        const size_t base = chain.size() - 1;
        passes.push_back(Pass{
            .pipeline = gauss_pipe,
            .layout = gauss_layout,
            .set = chain_sets[base],
            .framebuffer = *scratch_target.framebuffer,
            .extent = scratch_target.extent,
            .push = {.crop_rect = full_crop, .params = {sigma, 0.0f, 0.0f, 0.0f}},
        });
        passes.push_back(Pass{
            .pipeline = gauss_pipe,
            .layout = gauss_layout,
            .set = scratch_sets[0],
            .framebuffer = *chain[base].framebuffer,
            .extent = chain[base].extent,
            .push = {.crop_rect = full_crop, .params = {sigma, 1.0f, 0.0f, 0.0f}},
        });
    }

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=, passes = std::move(passes)](vk::CommandBuffer cmdbuf) {
        TransitionImageLayout(cmdbuf, source_handle, VK_IMAGE_LAYOUT_GENERAL);
        for (const auto& p : passes) {
            BeginRenderPass(cmdbuf, pass, p.framebuffer, p.extent);
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, p.pipeline);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, p.set, {});
            cmdbuf.PushConstants(p.layout, VK_SHADER_STAGE_FRAGMENT_BIT, p.push);
            cmdbuf.Draw(4, 1, 0, 0);
            cmdbuf.EndRenderPass();
        }
        BeginRenderPass(cmdbuf, pass, write_framebuffer, base_extent);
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
