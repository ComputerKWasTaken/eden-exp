// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdint>
#include <mutex>

#include "video_core/framebuffer_config.h"
#include "video_core/host_shaders/present_fill_frag_spv.h"
#include "video_core/host_shaders/present_fill_vert_spv.h"
#include "video_core/host_shaders/present_stereo_frag_spv.h"
#include "video_core/host_shaders/vulkan_present_frag_spv.h"
#include "video_core/host_shaders/vulkan_present_vert_spv.h"
#include "video_core/renderer_vulkan/present/fill_colour.h"
#include "video_core/renderer_vulkan/present/layer.h"
#include "video_core/renderer_vulkan/present/present_push_constants.h"
#include "video_core/renderer_vulkan/present/util.h"

#include "common/logging.h"
#include "video_core/renderer_vulkan/present/present_push_constants.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/present/window_adapt_pass.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

import common;
import common.frontend;
import common.settings;

namespace Vulkan {

WindowAdaptPass::WindowAdaptPass(const Device& device, MemoryAllocator& memory_allocator_,
                             VkFormat frame_format, vk::Sampler&& sampler_,
                             vk::ShaderModule&& fragment_shader_)
    : memory_allocator{memory_allocator_}
    , sampler(std::move(sampler_))
    , fragment_shader(std::move(fragment_shader_))
{
    CreateDescriptorSetLayout(device);
    CreatePipelineLayout(device);
    CreateVertexShader(device);
    CreateRenderPass(device, frame_format);
    CreatePipelines(device);
    overlay_shader = BuildShader(device, VULKAN_PRESENT_FRAG_SPV);
    overlay_sampler = CreateNearestNeighborSampler(device);
    overlay_pipeline = CreateWrappedCoverageBlendingPipeline(
        device, render_pass, pipeline_layout, std::tie(vertex_shader, overlay_shader));
    CreateFillPipeline(device);
    CreateStereoPipeline(device);
}

WindowAdaptPass::~WindowAdaptPass() = default;

void WindowAdaptPass::Draw(const Device& device, RasterizerVulkan& rasterizer, Scheduler& scheduler, size_t image_index,
                           std::list<Layer>& layers,
                           std::span<const Tegra::FramebufferConfig> configs,
                           const Layout::FramebufferLayout& layout, Frame* dst,
                           bool overlay_panels) {

    const VkFramebuffer host_framebuffer{*dst->framebuffer};
    const VkRenderPass renderpass{*render_pass};
    const VkPipelineLayout graphics_pipeline_layout{*pipeline_layout};
    const VkExtent2D render_area{
        .width = dst->width,
        .height = dst->height,
    };

    const size_t layer_count = configs.size();
    std::vector<PresentPushConstants> push_constants(layer_count);
    std::vector<VkDescriptorSet> descriptor_sets(layer_count);
    std::vector<VkPipeline> graphics_pipelines(layer_count);

    // Background fill (Settings::BackgroundFill): if a mode is selected and the
    // layout leaves a margin on any side, one fullscreen quad sampling layer 0
    // is drawn under the layers. Read per frame, so changing the setting needs
    // no pass recreation. The user's brightness/saturation multipliers are
    // read here; the sampling maths lives in present_fill.frag.
    const auto fill_mode = Settings::values.background_fill.GetValue();
    const int fill_blur_engine = Settings::values.background_fill_blur_engine.GetValue();
    const bool has_margin = layout.screen.left > 0 || layout.screen.top > 0 ||
                            layout.screen.right < layout.width ||
                            layout.screen.bottom < layout.height;
    bool draw_fill =
        fill_mode != Settings::BackgroundFill::Off && layer_count > 0 && has_margin;
    FillPushConstants fill_push{};
    {
        // No per-mode brightness/saturation bases: the params bases stay
        // 1.0, so the user's multipliers in tuning are the exact effective
        // values — a 100% brightness slider is gameplay brightness, for
        // every mode, with no hidden dimming under it.
        const f32 inv_width = 1.0f / static_cast<f32>(layout.width);
        const f32 inv_height = 1.0f / static_cast<f32>(layout.height);
        fill_push.inner_rect = {static_cast<f32>(layout.screen.left) * inv_width,
                                static_cast<f32>(layout.screen.top) * inv_height,
                                static_cast<f32>(layout.screen.right) * inv_width,
                                static_cast<f32>(layout.screen.bottom) * inv_height};
        fill_push.params = {static_cast<f32>(static_cast<u32>(fill_mode)), 1.0f, 1.0f, 0.0f};
        fill_push.tuning = {
            static_cast<f32>(Settings::values.background_fill_blur.GetValue()) / 100.0f,
            static_cast<f32>(Settings::values.background_fill_brightness.GetValue()) / 100.0f,
            static_cast<f32>(Settings::values.background_fill_saturation.GetValue()) / 100.0f,
            0.0f};
        fill_push.tuning2 = {
            static_cast<f32>(Settings::values.background_fill_edge_fade.GetValue()) / 100.0f,
            fill_blur_engine == 1 ? 1.0f : 0.0f, 0.0f, 0.0f};
        fill_push.bg_color = {Settings::values.bg_red.GetValue() / 255.0f,
                              Settings::values.bg_green.GetValue() / 255.0f,
                              Settings::values.bg_blue.GetValue() / 255.0f, 1.0f};
    }
    const VkPipelineLayout fill_graphics_layout{*fill_pipeline_layout};
    const VkPipeline fill_graphics_pipeline{*fill_pipeline};
    const VkPipelineLayout stereo_graphics_layout{*stereo_pipeline_layout};
    const VkPipeline stereo_graphics_pipeline{*stereo_pipeline};

    auto layer_it = layers.begin();
    for (size_t i = 0; i < layer_count; i++) {
        switch (configs[i].blending) {
        case Tegra::BlendMode::Opaque:
        default:
            graphics_pipelines[i] = *opaque_pipeline;
            break;
        case Tegra::BlendMode::Premultiplied:
            graphics_pipelines[i] = *premultiplied_pipeline;
            break;
        case Tegra::BlendMode::Coverage:
            graphics_pipelines[i] = *coverage_pipeline;
            break;
        }

        layer_it->ConfigureDraw(device, &push_constants[i], &descriptor_sets[i], rasterizer, *sampler,
                                image_index, configs[i], layout);
        layer_it++;
    }

    // StereoSBS coordination: when the stereo effect is in the active chain,
    // this pass composites the eye pair itself, across the full window (see
    // present_stereo.frag), and the background fill stands down for the
    // frame. The pair leaves no margins to fill, and the fill must never
    // sample the pair as a flat frame — its edge smearing is what tore the
    // fx-chain version of the effect apart.
    const bool stereo_active = layer_count > 0 && layers.front().IsStereoActive();
    if (stereo_active) {
        draw_fill = false;
    }

    VkDescriptorSet fill_blur_set{};
    VkDescriptorSet fill_image_set{};
    if (draw_fill) {
        // Layer 0's crop, now that ConfigureDraw has settled it: the fill
        // samples the same image, whose emulated content may occupy only a
        // sub-rect of the texture.
        const auto& crop = layers.front().GetCropRect();
        fill_push.crop_rect = {crop.left, crop.top, crop.right, crop.bottom};

        // Pipeline selection: the blur pipeline serves Blur (strength above
        // zero) and Edge (fixed heavy strength); the colour pipeline serves
        // Colour. Blur at 0% skips any pipeline entirely: the shader mirrors
        // the sharp image. Other cases leave set 1 pointing at layer 0's
        // image, unsampled. The two pipelines' histories are independent:
        // whichever did not run this frame is not live.
        VkImageView blur_view = layers.front().GetPresentImageView();
        VkSampler fill_output_sampler = *fill_sampler;
        const f32 blur_strength =
            static_cast<f32>(Settings::values.background_fill_blur.GetValue()) / 100.0f;
        const f32 smoothing =
            static_cast<f32>(Settings::values.background_fill_motion_smoothing.GetValue()) /
            100.0f;
        const f32 alpha = 1.0f - 0.92f * smoothing;
        const bool use_blur_pipeline =
            fill_mode == Settings::BackgroundFill::Edge ||
            (fill_mode == Settings::BackgroundFill::Blur && blur_strength > 0.0f);
        if (fill_mode == Settings::BackgroundFill::Colour) {
            if (!fill_colour) {
                fill_colour.emplace(device, memory_allocator);
            }
            if (!fill_colour_history_live) {
                fill_colour->InvalidateHistory();
            }
            const f32 strip_fraction =
                static_cast<f32>(Settings::values.background_fill_colour_width.GetValue()) /
                100.0f;
            blur_view = fill_colour->Draw(device, scheduler, image_index,
                                          layers.front().GetPresentImage(),
                                          layers.front().GetPresentImageView(), crop,
                                          strip_fraction, alpha);
            fill_push.params[3] = 1.0f;
            fill_colour_history_live = true;
            fill_history_live = false;
        } else if (use_blur_pipeline) {
            if (!fill_blur) {
                fill_blur.emplace(device, memory_allocator);
            }
            const auto blur_engine = fill_blur_engine == 1 ? FillBlur::Engine::MipLod
                                                            : FillBlur::Engine::Single;
            if (!fill_history_live || fill_blur_last_mode != fill_mode ||
                fill_blur_last_engine != fill_blur_engine) {
                fill_blur->InvalidateHistory(blur_engine);
            }
            fill_blur_last_mode = fill_mode;
            fill_blur_last_engine = fill_blur_engine;
            const VkExtent2D content_extent{
                .width = static_cast<u32>(layout.screen.right - layout.screen.left),
                .height = static_cast<u32>(layout.screen.bottom - layout.screen.top),
            };
            if (blur_engine == FillBlur::Engine::MipLod) {
                // MipLod: the strength is an LOD into the blur pipeline's
                // mip pyramid, handed to the fill shader through tuning.x
                // — the slider scaled over the useful LOD range for Blur, a
                // fixed deep LOD for Edge, where only the scene's edge
                // colours should survive. The pyramid runs 7 levels deep,
                // but the blur reads as fully blurred by about LOD 5.25, so
                // the slider's full range maps to 0..5.25 instead of the
                // full depth.
                const f32 fill_lod =
                    fill_mode == Settings::BackgroundFill::Edge ? 3.5f : 5.25f * blur_strength;
                fill_push.tuning[0] = fill_lod;
                blur_view = fill_blur->DrawMipLod(device, scheduler, image_index,
                                                  layers.front().GetPresentImage(),
                                                  layers.front().GetPresentImageView(),
                                                  content_extent, crop, alpha);
                fill_output_sampler = *fill_mip_sampler;
            } else {
                // Single: the strength is the down pass's blur radius in
                // source texels: the slider scaled up for Blur, a fixed
                // heavy value for Edge, where only the scene's edge colours
                // should survive.
                const f32 strength =
                    fill_mode == Settings::BackgroundFill::Edge ? 1.5f : 24.0f * blur_strength;
                fill_push.tuning[0] = 0.0f;
                blur_view = fill_blur->DrawSingle(device, scheduler, image_index,
                                                  layers.front().GetPresentImage(),
                                                  layers.front().GetPresentImageView(),
                                                  content_extent, crop, strength, alpha);
            }
            fill_push.params[3] = 1.0f;
            fill_history_live = true;
            fill_colour_history_live = false;
        } else {
            fill_history_live = false;
            fill_colour_history_live = false;
        }
        // Set 1: the pipeline output (or layer 0's image when no pipeline
        // ran). The sampler follows the output: the mip-capable sampler
        // only for the MipLod engine's pyramid, the plain fill sampler for
        // the Single engine, Colour, and the no-pipeline fallbacks.
        fill_blur_set = fill_blur_sets[image_index % fill_blur_sets.size()];
        std::vector<VkDescriptorImageInfo> image_infos;
        const std::vector updates{CreateWriteDescriptorSet(image_infos, fill_output_sampler,
                                                          blur_view, fill_blur_set, 0)};
        device.GetLogical().UpdateDescriptorSets(updates, {});
        // Set 0: the fill's own set for layer 0's image, also with the fill
        // sampler — never the layer's own set, which carries the present
        // filter's sampler.
        fill_image_set = fill_image_sets[image_index % fill_image_sets.size()];
        std::vector<VkDescriptorImageInfo> fill_image_infos;
        const std::vector fill_updates{CreateWriteDescriptorSet(
            fill_image_infos, *fill_sampler, layers.front().GetPresentImageView(), fill_image_set,
            0)};
        device.GetLogical().UpdateDescriptorSets(fill_updates, {});
    } else {
        fill_history_live = false;
        fill_colour_history_live = false;
    }

    // The stereo pass's descriptor sets and push constants, settled now that
    // layer 0's ConfigureDraw has run: set 0 is layer 0's present image, set
    // 1 the depth paired with it (the present image stands in as a dummy
    // when no depth was paired, with params.w telling the shader so). Both
    // go through the fill sampler, like the fill's own sets.
    StereoPushConstants stereo_push{};
    VkDescriptorSet stereo_image_set{};
    VkDescriptorSet stereo_depth_set{};
    if (stereo_active) {
        const auto& layer0 = layers.front();
        const auto& crop = layer0.GetCropRect();
        const auto& params = layer0.GetStereoParams();
        const VkImageView depth_view = layer0.GetPresentDepthView();
        const bool has_depth = depth_view != VK_NULL_HANDLE;
        stereo_push.crop_rect = {crop.left, crop.top, crop.right, crop.bottom};
        stereo_push.params = {params.separation, params.convergence, params.depth_curve,
                              has_depth ? 1.0f : 0.0f};
        stereo_push.flags = {params.reverse_depth ? 1.0f : 0.0f, params.swap_eyes ? 1.0f : 0.0f,
                             params.debug_depth ? 1.0f : 0.0f, 0.0f};

        stereo_image_set = stereo_image_sets[image_index % stereo_image_sets.size()];
        std::vector<VkDescriptorImageInfo> stereo_image_infos;
        const std::vector stereo_image_updates{CreateWriteDescriptorSet(
            stereo_image_infos, *fill_sampler, layer0.GetPresentImageView(), stereo_image_set, 0)};
        device.GetLogical().UpdateDescriptorSets(stereo_image_updates, {});

        stereo_depth_set = stereo_depth_sets[image_index % stereo_depth_sets.size()];
        std::vector<VkDescriptorImageInfo> stereo_depth_infos;
        const std::vector stereo_depth_updates{CreateWriteDescriptorSet(
            stereo_depth_infos, *fill_sampler,
            has_depth ? depth_view : layer0.GetPresentImageView(), stereo_depth_set, 0)};
        device.GetLogical().UpdateDescriptorSets(stereo_depth_updates, {});
    }

    // The overlay panels (see common/overlay_panels.ixx): one more quad each, straight-alpha,
    // drawn last.
    std::array<bool, Common::OverlayPanelCount> overlay_draw{};
    std::array<PresentPushConstants, Common::OverlayPanelCount> overlay_push{};
    std::array<VkDescriptorSet, Common::OverlayPanelCount> overlay_set{};
    auto& panels = Common::GetOverlayPanels();
    for (size_t o = 0; overlay_panels && o < panels.size(); ++o) {
        auto& overlay_frame = panels[o];
        auto& quad = overlays[o];
        std::scoped_lock lock{overlay_frame.mutex};
        if (!overlay_frame.enabled || overlay_frame.pixels.empty() || overlay_frame.width == 0 ||
            overlay_frame.height == 0) {
            continue;
        }
        constexpr VkFormat overlay_format = VK_FORMAT_R8G8B8A8_UNORM;
        const VkExtent2D extent{overlay_frame.width, overlay_frame.height};
        if (!quad.ready || quad.extent.width != extent.width ||
            quad.extent.height != extent.height) {
            // (A frame still on the GPU may be drawing the old image: replaced once it's done)
            scheduler.Wait(quad.used_tick);
            quad.image = CreateWrappedImage(memory_allocator, extent, overlay_format);
            quad.view = CreateWrappedImageView(device, quad.image, overlay_format);
            quad.pool = CreateWrappedDescriptorPool(device, 1, 1);
            const std::vector layouts(1u, *descriptor_set_layout);
            quad.sets = CreateWrappedDescriptorSets(quad.pool, layouts);
            quad.extent = extent;
            quad.ready = true;
            quad.version = 0;
        }
        if (quad.version != overlay_frame.version) {
            // Copied through one of the panel's two staging buffers: only that buffer's last
            // copy is waited for, never the whole GPU
            const std::size_t k = quad.next_staging;
            quad.next_staging ^= 1;
            scheduler.Wait(quad.staging_tick[k]);
            auto& staging = quad.staging[k];
            const std::size_t bytes = overlay_frame.pixels.size();
            if (!staging || quad.staging_size[k] < bytes) {
                const VkBufferCreateInfo staging_ci{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = bytes,
                    .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                };
                staging = memory_allocator.CreateBuffer(staging_ci, MemoryUsage::Upload);
                quad.staging_size[k] = bytes;
            }
            std::ranges::copy(overlay_frame.pixels, staging.Mapped().begin());
            staging.Flush();
            const VkBuffer source = *staging;
            const VkImage target = *quad.image;
            const VkBufferImageCopy region{
                .bufferOffset = 0,
                .bufferRowLength = extent.width,
                .bufferImageHeight = extent.height,
                .imageSubresource{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                  .mipLevel = 0,
                                  .baseArrayLayer = 0,
                                  .layerCount = 1},
                .imageOffset{},
                .imageExtent{.width = extent.width, .height = extent.height, .depth = 1},
            };
            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.Record([source, target, region](vk::CommandBuffer cmdbuf) {
                TransitionImageLayout(cmdbuf, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      VK_IMAGE_LAYOUT_UNDEFINED);
                cmdbuf.CopyBufferToImage(source, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         std::array{region});
                TransitionImageLayout(cmdbuf, target, VK_IMAGE_LAYOUT_GENERAL,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            });
            quad.staging_tick[k] = scheduler.CurrentTick();
            quad.version = overlay_frame.version;
            const VkDescriptorImageInfo image_info{
                .sampler = *overlay_sampler,
                .imageView = *quad.view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            const VkWriteDescriptorSet write{
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = quad.sets[0],
                .dstBinding = 0,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo = &image_info,
                .pBufferInfo = nullptr,
                .pTexelBufferView = nullptr,
            };
            device.GetLogical().UpdateDescriptorSets(std::array{write}, {});
        }
        overlay_set[o] = quad.sets[0];

        auto& push = overlay_push[o];
        push.modelview_matrix =
            MakeOrthographicMatrix(f32(layout.width), static_cast<f32>(layout.height));
        const auto& screen = layout.screen;
        const auto place = Common::PlaceOverlayPanel(overlay_frame, f32(screen.left),
                                                     f32(screen.top), f32(screen.right),
                                                     f32(screen.bottom));
        const f32 w = place.width;
        const f32 h = place.height;
        const f32 x = place.x;
        const f32 y = place.y;
        push.vertices[0] = ScreenRectVertex(x, y, 0.f, 0.f);
        push.vertices[1] = ScreenRectVertex(x + w, y, 1.f, 0.f);
        push.vertices[2] = ScreenRectVertex(x, y + h, 0.f, 1.f);
        push.vertices[3] = ScreenRectVertex(x + w, y + h, 1.f, 1.f);
        overlay_draw[o] = true;
        quad.used_tick = scheduler.CurrentTick();

        static u32 logged_quads = 0;
        if (logged_quads < 3) {
            ++logged_quads;
            LOG_INFO(Render_Vulkan, "overlay: quad drawn {}x{} at {},{}", extent.width,
                     extent.height, x, y);
        }
    }

    scheduler.Record([=, this](vk::CommandBuffer cmdbuf) {
        const f32 bg_red = Settings::values.bg_red.GetValue() / 255.0f;
        const f32 bg_green = Settings::values.bg_green.GetValue() / 255.0f;
        const f32 bg_blue = Settings::values.bg_blue.GetValue() / 255.0f;
        const VkClearAttachment clear_attachment{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .colorAttachment = 0,
            .clearValue =
                {
                    .color = {.float32 = {bg_red, bg_green, bg_blue, 1.0f}},
                },
        };
        const VkClearRect clear_rect{
            .rect =
                {
                    .offset = {0, 0},
                    .extent = render_area,
                },
            .baseArrayLayer = 0,
            .layerCount = 1,
        };

        BeginRenderPass(cmdbuf, renderpass, host_framebuffer, render_area);
        cmdbuf.ClearAttachments({clear_attachment}, {clear_rect});

        if (draw_fill) {
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, fill_graphics_pipeline);
            cmdbuf.PushConstants(fill_graphics_layout, VK_SHADER_STAGE_FRAGMENT_BIT, fill_push);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, fill_graphics_layout, 0,
                                      std::array{fill_image_set, fill_blur_set}, {});
            cmdbuf.Draw(4, 1, 0, 0);
        }

        if (stereo_active) {
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, stereo_graphics_pipeline);
            cmdbuf.PushConstants(stereo_graphics_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                                 stereo_push);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, stereo_graphics_layout, 0,
                                      std::array{stereo_image_set, stereo_depth_set}, {});
            cmdbuf.Draw(4, 1, 0, 0);
        }

        for (size_t i = 0; i < layer_count; i++) {
            // The stereo quad above already drew layer 0 across the full
            // window; its own quad would paint the flat frame over the pair.
            if (stereo_active && i == 0) {
                continue;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipelines[i]);
            cmdbuf.PushConstants(graphics_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                                 push_constants[i]);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline_layout, 0,
                                      descriptor_sets[i], {});
            cmdbuf.Draw(4, 1, 0, 0);
        }

        for (size_t o = 0; o < overlay_draw.size(); ++o) {
            if (!overlay_draw[o]) {
                continue;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *overlay_pipeline);
            cmdbuf.PushConstants(graphics_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
                                 overlay_push[o]);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline_layout,
                                      0, overlay_set[o], {});
            cmdbuf.Draw(4, 1, 0, 0);
        }

        cmdbuf.EndRenderPass();
    });
}

VkDescriptorSetLayout WindowAdaptPass::GetDescriptorSetLayout() {
    return *descriptor_set_layout;
}

VkRenderPass WindowAdaptPass::GetRenderPass() {
    return *render_pass;
}

void WindowAdaptPass::CreateDescriptorSetLayout(const Device& device) {
    descriptor_set_layout =
        CreateWrappedDescriptorSetLayout(device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
}

void WindowAdaptPass::CreatePipelineLayout(const Device& device) {
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .offset = 0,
        .size = sizeof(PresentPushConstants),
    };

    pipeline_layout = device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = descriptor_set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
}

void WindowAdaptPass::CreateVertexShader(const Device& device) {
    vertex_shader = BuildShader(device, VULKAN_PRESENT_VERT_SPV);
}

void WindowAdaptPass::CreateRenderPass(const Device& device, VkFormat frame_format) {
    render_pass = CreateWrappedRenderPass(device, frame_format, VK_IMAGE_LAYOUT_UNDEFINED);
}

void WindowAdaptPass::CreateFillPipeline(const Device& device) {
    fill_vertex_shader = BuildShader(device, PRESENT_FILL_VERT_SPV);
    fill_fragment_shader = BuildShader(device, PRESENT_FILL_FRAG_SPV);

    // Set 1 is the pipeline's output, bound alongside the fill's own set 0.
    fill_blur_set_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
    fill_blur_pool = CreateWrappedDescriptorPool(device, 8, 8);
    const std::vector blur_layouts(8, *fill_blur_set_layout);
    fill_blur_sets = CreateWrappedDescriptorSets(fill_blur_pool, blur_layouts);

    // The fill's own sampler and set-0 sets for layer 0's image: the fill
    // always samples through these, never through a layer's set.
    fill_sampler = CreateFillSampler(device);
    fill_mip_sampler = CreateFillMipSampler(device);
    fill_image_pool = CreateWrappedDescriptorPool(device, 8, 8);
    const std::vector image_layouts(8, *descriptor_set_layout);
    fill_image_sets = CreateWrappedDescriptorSets(fill_image_pool, image_layouts);

    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(FillPushConstants),
    };

    const std::array set_layouts{*descriptor_set_layout, *fill_blur_set_layout};
    fill_pipeline_layout = device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = static_cast<u32>(set_layouts.size()),
        .pSetLayouts = set_layouts.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
    fill_pipeline = CreateWrappedPipeline(device, render_pass, fill_pipeline_layout,
                                          std::tie(fill_vertex_shader, fill_fragment_shader));
}

void WindowAdaptPass::CreateStereoPipeline(const Device& device) {
    // The stereo quad reuses the fill's fullscreen vertex shader: window UV
    // from the vertex index alone, no vertex push constants.
    stereo_vertex_shader = BuildShader(device, PRESENT_FILL_VERT_SPV);
    stereo_fragment_shader = BuildShader(device, PRESENT_STEREO_FRAG_SPV);

    stereo_depth_set_layout = CreateWrappedDescriptorSetLayout(
        device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});
    stereo_image_pool = CreateWrappedDescriptorPool(device, 8, 8);
    const std::vector image_layouts(8, *descriptor_set_layout);
    stereo_image_sets = CreateWrappedDescriptorSets(stereo_image_pool, image_layouts);
    stereo_depth_pool = CreateWrappedDescriptorPool(device, 8, 8);
    const std::vector depth_layouts(8, *stereo_depth_set_layout);
    stereo_depth_sets = CreateWrappedDescriptorSets(stereo_depth_pool, depth_layouts);

    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(StereoPushConstants),
    };

    const std::array set_layouts{*descriptor_set_layout, *stereo_depth_set_layout};
    stereo_pipeline_layout = device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = static_cast<u32>(set_layouts.size()),
        .pSetLayouts = set_layouts.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
    stereo_pipeline = CreateWrappedPipeline(device, render_pass, stereo_pipeline_layout,
                                            std::tie(stereo_vertex_shader, stereo_fragment_shader));
}

void WindowAdaptPass::CreatePipelines(const Device& device) {
    opaque_pipeline = CreateWrappedPipeline(device, render_pass, pipeline_layout,
                                            std::tie(vertex_shader, fragment_shader));
    premultiplied_pipeline = CreateWrappedPremultipliedBlendingPipeline(
        device, render_pass, pipeline_layout, std::tie(vertex_shader, fragment_shader));
    coverage_pipeline = CreateWrappedCoverageBlendingPipeline(
        device, render_pass, pipeline_layout, std::tie(vertex_shader, fragment_shader));
}

} // namespace Vulkan
