// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <vector>

#include "video_core/host_shaders/present_fill_blend_frag_spv.h"
#include "video_core/host_shaders/present_fill_down_frag_spv.h"
#include "video_core/host_shaders/present_fill_vert_spv.h"
#include "video_core/renderer_vulkan/present/fill_blur.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

import common;
import common.types;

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

// CreateWrappedImage with a real mip chain: same usage, but mipLevels > 1
// so the image can hold a pyramid and be sampled at any level of it.
vk::Image CreateMipImage(MemoryAllocator& allocator, VkExtent2D dimensions, VkFormat format,
                         u32 levels) {
    const VkImageCreateInfo image_ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {.width = dimensions.width, .height = dimensions.height, .depth = 1},
        .mipLevels = levels,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    return allocator.CreateImage(image_ci);
}

// CreateWrappedImageView over an explicit mip range: level_count 1 with a
// base level for render targets and pyramid sources, or the whole chain
// for the sampled result.
vk::ImageView CreateMipImageView(const Device& device, vk::Image& image, VkFormat format,
                                 u32 base_level, u32 level_count) {
    return device.GetLogical().CreateImageView(VkImageViewCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = *image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .components{},
        .subresourceRange{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                          .baseMipLevel = base_level,
                          .levelCount = level_count,
                          .baseArrayLayer = 0,
                          .layerCount = 1},
    });
}

} // namespace

FillBlur::FillBlur(const Device& device, MemoryAllocator& memory_allocator_)
    : memory_allocator{memory_allocator_} {
    // Neither engine is built here: each is created by its first Draw, so
    // an engine the user never selects costs nothing.
    (void)device;
}

FillBlur::~FillBlur() = default;

VkImageView FillBlur::DrawSingle(const Device& device, Scheduler& scheduler, size_t image_index,
                                 VkImage source_image, VkImageView source_image_view,
                                 VkExtent2D content_extent,
                                 const Common::Rectangle<f32>& crop_rect, f32 strength,
                                 f32 alpha) {
    if (!single_engine) {
        single_engine.emplace(device, memory_allocator);
    }
    return single_engine->Draw(device, scheduler, image_index, source_image, source_image_view,
                               content_extent, crop_rect, strength, alpha);
}

VkImageView FillBlur::DrawMipLod(const Device& device, Scheduler& scheduler, size_t image_index,
                                 VkImage source_image, VkImageView source_image_view,
                                 VkExtent2D content_extent,
                                 const Common::Rectangle<f32>& crop_rect, f32 alpha) {
    if (!mip_engine) {
        mip_engine.emplace(device, memory_allocator);
    }
    return mip_engine->Draw(device, scheduler, image_index, source_image, source_image_view,
                            content_extent, crop_rect, alpha);
}

void FillBlur::InvalidateHistory(Engine engine) {
    if (engine == Engine::Single && single_engine) {
        single_engine->history_valid = false;
    } else if (engine == Engine::MipLod && mip_engine) {
        mip_engine->history_valid = false;
    }
}

FillBlur::SingleEngine::SingleEngine(const Device& device, MemoryAllocator& memory_allocator_)
    : memory_allocator{memory_allocator_} {
    sampler = CreateFillSampler(device);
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
        device, MAX_IMAGE_INDEX + MAX_CHAIN_LEVELS + 5, MAX_IMAGE_INDEX + MAX_CHAIN_LEVELS + 3);
    const std::vector source_layouts(MAX_IMAGE_INDEX, *single_layout);
    source_sets = CreateWrappedDescriptorSets(descriptor_pool, source_layouts);
    const std::vector chain_layouts(MAX_CHAIN_LEVELS, *single_layout);
    chain_sets = CreateWrappedDescriptorSets(descriptor_pool, chain_layouts);
    const std::vector blend_layouts(2, *blend_layout);
    blend_sets = CreateWrappedDescriptorSets(descriptor_pool, blend_layouts);
}

FillBlur::SingleEngine::~SingleEngine() = default;

void FillBlur::SingleEngine::CreateTargets(const Device& device, Scheduler& scheduler,
                             VkExtent2D content_extent) {
    scheduler.Wait(used_tick);
    config_content = content_extent;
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
    chain.push_back(make_target(8));
    // History lives at the same 1/8 resolution as the downsample target.
    history_targets = {make_target(8), make_target(8)};
    history_valid = false;
    UpdateChainDescriptorSets(device);
    UpdateBlendDescriptorSets(device);
}

void FillBlur::SingleEngine::UpdateSourceDescriptorSet(const Device& device, VkImageView source_image_view,
                                         size_t image_index) {
    std::vector<VkDescriptorImageInfo> image_infos;
    const std::vector updates{CreateWriteDescriptorSet(
        image_infos, *sampler, source_image_view, source_sets[image_index % MAX_IMAGE_INDEX], 0)};
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FillBlur::SingleEngine::UpdateChainDescriptorSets(const Device& device) {
    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(chain.size());
    std::vector<VkWriteDescriptorSet> updates;
    for (size_t i = 0; i < chain.size(); i++) {
        updates.push_back(
            CreateWriteDescriptorSet(image_infos, *sampler, *chain[i].view, chain_sets[i], 0));
    }
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FillBlur::SingleEngine::UpdateBlendDescriptorSets(const Device& device) {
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

VkImageView FillBlur::SingleEngine::Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                           VkImage source_image, VkImageView source_image_view,
                           VkExtent2D content_extent,
                           const Common::Rectangle<f32>& crop_rect, f32 strength, f32 alpha) {
    if (content_extent.width != config_content.width ||
        content_extent.height != config_content.height) {
        CreateTargets(device, scheduler, content_extent);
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
    const VkPipeline blend_pipe = *blend_pipeline;
    const VkPipelineLayout down_layout = *down_pipeline_layout;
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
    passes.push_back(Pass{
        .pipeline = down_pipe,
        .layout = down_layout,
        .set = source_set,
        .framebuffer = *chain[0].framebuffer,
        .extent = chain[0].extent,
        .push = {.crop_rect = crop, .params = {strength, 0.0f, 0.0f, 0.0f}},
    });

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

FillBlur::MipEngine::MipEngine(const Device& device, MemoryAllocator& memory_allocator_)
    : memory_allocator{memory_allocator_} {
    sampler = CreateFillSampler(device);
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
    // Pool accounting, exactly: MAX_IMAGE_INDEX source sets (1 descriptor
    // each), 2 blend sets (2 each), and 2 banks of MAX_MIP_LEVELS - 1
    // pyramid source sets (1 each). The v3.1 pool was sized to its exact
    // need with zero headroom; this one is too, so the counts are spelled
    // out rather than padded.
    descriptor_pool = CreateWrappedDescriptorPool(
        device, MAX_IMAGE_INDEX + 4 + 2 * (MAX_MIP_LEVELS - 1),
        MAX_IMAGE_INDEX + 2 + 2 * (MAX_MIP_LEVELS - 1));
    const std::vector source_layouts(MAX_IMAGE_INDEX, *single_layout);
    source_sets = CreateWrappedDescriptorSets(descriptor_pool, source_layouts);
    const std::vector mip_layouts(MAX_MIP_LEVELS - 1, *single_layout);
    for (auto& bank : mip_sets) {
        bank = CreateWrappedDescriptorSets(descriptor_pool, mip_layouts);
    }
    const std::vector blend_layouts(2, *blend_layout);
    blend_sets = CreateWrappedDescriptorSets(descriptor_pool, blend_layouts);
}

FillBlur::MipEngine::~MipEngine() = default;

void FillBlur::MipEngine::CreateTargets(const Device& device, Scheduler& scheduler,
                             VkExtent2D content_extent) {
    scheduler.Wait(used_tick);
    config_content = content_extent;
    // Pyramid depth: the natural halving count of the larger dimension,
    // capped at MAX_MIP_LEVELS. Level i is the content extent halved i
    // times (integer halving, floored at 1).
    mip_levels = 1;
    const u32 max_dim = std::max(content_extent.width, content_extent.height);
    while (mip_levels < MAX_MIP_LEVELS && (max_dim >> mip_levels) > 0) {
        ++mip_levels;
    }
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
    frame_target = make_target(1);
    const auto make_mip_target = [&] {
        MipTarget target;
        target.image = CreateMipImage(memory_allocator, content_extent, FORMAT, mip_levels);
        target.full_view = CreateMipImageView(device, target.image, FORMAT, 0, mip_levels);
        for (u32 level = 0; level < mip_levels; level++) {
            const VkExtent2D extent{
                .width = std::max(1u, content_extent.width >> level),
                .height = std::max(1u, content_extent.height >> level),
            };
            target.level_views.push_back(
                CreateMipImageView(device, target.image, FORMAT, level, 1));
            target.level_framebuffers.push_back(CreateWrappedFramebuffer(
                device, render_pass, target.level_views.back(), extent));
            target.level_extents.push_back(extent);
        }
        return target;
    };
    history_targets = {make_mip_target(), make_mip_target()};
    history_valid = false;
    UpdateBlendDescriptorSets(device);
    UpdateMipDescriptorSets(device);
}

void FillBlur::MipEngine::UpdateSourceDescriptorSet(const Device& device, VkImageView source_image_view,
                                         size_t image_index) {
    std::vector<VkDescriptorImageInfo> image_infos;
    const std::vector updates{CreateWriteDescriptorSet(
        image_infos, *sampler, source_image_view, source_sets[image_index % MAX_IMAGE_INDEX], 0)};
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FillBlur::MipEngine::UpdateBlendDescriptorSets(const Device& device) {
    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(4);
    std::vector<VkWriteDescriptorSet> updates;
    for (size_t i = 0; i < 2; i++) {
        updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler, *frame_target.view,
                                                   blend_sets[i], 0));
        updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler,
                                                   *history_targets[i].full_view, blend_sets[i], 1));
    }
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void FillBlur::MipEngine::UpdateMipDescriptorSets(const Device& device) {
    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(2 * (MAX_MIP_LEVELS - 1));
    std::vector<VkWriteDescriptorSet> updates;
    for (size_t i = 0; i < 2; i++) {
        for (u32 level = 0; level + 1 < mip_levels; level++) {
            updates.push_back(CreateWriteDescriptorSet(image_infos, *sampler,
                                                       *history_targets[i].level_views[level],
                                                       mip_sets[i][level], 0));
        }
    }
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

VkImageView FillBlur::MipEngine::Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                           VkImage source_image, VkImageView source_image_view,
                           VkExtent2D content_extent,
                           const Common::Rectangle<f32>& crop_rect, f32 alpha) {
    if (content_extent.width != config_content.width ||
        content_extent.height != config_content.height) {
        CreateTargets(device, scheduler, content_extent);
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
    const VkPipeline blend_pipe = *blend_pipeline;
    const VkPipelineLayout down_layout = *down_pipeline_layout;
    const VkPipelineLayout blend_layout_handle = *blend_pipeline_layout;
    const VkDescriptorSet source_set = source_sets[image_index % MAX_IMAGE_INDEX];
    const VkDescriptorSet blend_set = blend_sets[read_index];
    const VkImage source_handle = source_image;

    struct Pass {
        VkPipeline pipeline;
        VkPipelineLayout layout;
        VkDescriptorSet set;
        VkFramebuffer framebuffer;
        VkExtent2D extent;
        DownPushConstants push;
    };
    const std::array<f32, 4> crop{crop_rect.left, crop_rect.top, crop_rect.right,
                                  crop_rect.bottom};
    const std::array<f32, 4> full_crop{0.0f, 0.0f, 1.0f, 1.0f};
    const MipTarget& write_target = history_targets[write_index];

    std::vector<Pass> down_passes;
    // Staging: an identity resample of the game image through its crop
    // into the blend's input — radius 0 lands every tap of the down
    // shader on the same point. Prefiltering is the pyramid's job now.
    down_passes.push_back(Pass{
        .pipeline = down_pipe,
        .layout = down_layout,
        .set = source_set,
        .framebuffer = *frame_target.framebuffer,
        .extent = frame_target.extent,
        .push = {.crop_rect = crop, .params = {0.0f, 0.0f, 0.0f, 0.0f}},
    });
    // Pyramid generation, run after the blend has written level 0 of the
    // write history image: each level takes the previous one at radius
    // 2.0 source-level texels, the anti-aliased halving, so every level is
    // a clean area average of the one above.
    for (u32 level = 1; level < mip_levels; level++) {
        down_passes.push_back(Pass{
            .pipeline = down_pipe,
            .layout = down_layout,
            .set = mip_sets[write_index][level - 1],
            .framebuffer = *write_target.level_framebuffers[level],
            .extent = write_target.level_extents[level],
            .push = {.crop_rect = full_crop, .params = {2.0f, 0.0f, 0.0f, 0.0f}},
        });
    }
    const VkFramebuffer blend_framebuffer = *write_target.level_framebuffers[0];
    const VkExtent2D content_extent_snapshot = config_content;

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=, down_passes = std::move(down_passes)](vk::CommandBuffer cmdbuf) {
        TransitionImageLayout(cmdbuf, source_handle, VK_IMAGE_LAYOUT_GENERAL);
        const auto run_down_pass = [&](const Pass& p) {
            BeginRenderPass(cmdbuf, pass, p.framebuffer, p.extent);
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, p.pipeline);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, p.set, {});
            cmdbuf.PushConstants(p.layout, VK_SHADER_STAGE_FRAGMENT_BIT, p.push);
            cmdbuf.Draw(4, 1, 0, 0);
            cmdbuf.EndRenderPass();
        };
        // Order matters: stage this frame, blend it into the write
        // history image's level 0, then build that image's pyramid.
        run_down_pass(down_passes[0]);
        BeginRenderPass(cmdbuf, pass, blend_framebuffer, content_extent_snapshot);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, blend_pipe);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, blend_layout_handle, 0,
                                  blend_set, {});
        cmdbuf.PushConstants(blend_layout_handle, VK_SHADER_STAGE_FRAGMENT_BIT, blend_push);
        cmdbuf.Draw(4, 1, 0, 0);
        cmdbuf.EndRenderPass();
        for (size_t i = 1; i < down_passes.size(); i++) {
            run_down_pass(down_passes[i]);
        }
    });

    history_index = write_index;
    history_valid = true;
    used_tick = scheduler.CurrentTick();
    return *history_targets[write_index].full_view;
}

} // namespace Vulkan
