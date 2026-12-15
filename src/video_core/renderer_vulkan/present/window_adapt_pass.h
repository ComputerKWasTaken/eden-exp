// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <cstdint>
#include <list>
#include <optional>

#include "video_core/renderer_vulkan/present/fill_blur.h"
#include "video_core/renderer_vulkan/present/fill_colour.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

import common;
import common.frontend;
import common.settings;

namespace Tegra {
struct FramebufferConfig;
}

namespace Vulkan {

class Device;
class MemoryAllocator;
struct Frame;
class Layer;
class Scheduler;
class RasterizerVulkan;

class WindowAdaptPass final {
public:
    explicit WindowAdaptPass(const Device& device, MemoryAllocator& memory_allocator,
                             VkFormat frame_format, vk::Sampler&& sampler,
                             vk::ShaderModule&& fragment_shader);
    ~WindowAdaptPass();

    /// (With the overlay panels on top only where asked: the screen's, not a capture)
    void Draw(const Device& device, RasterizerVulkan& rasterizer, Scheduler& scheduler, size_t image_index,
              std::list<Layer>& layers, std::span<const Tegra::FramebufferConfig> configs,
              const Layout::FramebufferLayout& layout, Frame* dst, bool overlay_panels = false);

    VkDescriptorSetLayout GetDescriptorSetLayout();
    VkRenderPass GetRenderPass();

private:
    void CreateDescriptorSetLayout(const Device& device);
    void CreatePipelineLayout(const Device& device);
    void CreateVertexShader(const Device& device);
    void CreateRenderPass(const Device& device, VkFormat frame_format);
    void CreatePipelines(const Device& device);
    void CreateFillPipeline(const Device& device);
    void CreateStereoPipeline(const Device& device);

    MemoryAllocator& memory_allocator;

    vk::DescriptorSetLayout descriptor_set_layout;
    vk::PipelineLayout pipeline_layout;
    vk::Sampler sampler;
    vk::ShaderModule vertex_shader;
    vk::ShaderModule fragment_shader;
    vk::RenderPass render_pass;
    vk::Pipeline opaque_pipeline;
    vk::Pipeline premultiplied_pipeline;
    vk::Pipeline coverage_pipeline;

    // The overlay panels' own pipeline: the plain present shader, pixel for pixel (the scaling
    // filter's shader would blur their text)
    vk::ShaderModule overlay_shader;
    vk::Sampler overlay_sampler;
    vk::Pipeline overlay_pipeline;

    // The background fill's own pipeline and layout (present_fill shaders): drawn under
    // the layers to fill the pillarbox/letterbox margins. It cannot share the present
    // pipeline layout: PresentPushConstants already uses the full 128-byte push constant
    // minimum, so the fill gets a small fragment-stage block of its own instead.
    vk::ShaderModule fill_vertex_shader;
    vk::ShaderModule fill_fragment_shader;
    vk::PipelineLayout fill_pipeline_layout;
    vk::Pipeline fill_pipeline;

    // The blur pipelines behind the Blur / Edge modes (the Single and
    // MipLod engines, each with temporal smoothing), created on first use.
    // The fill shader samples the selected engine's output through
    // descriptor set 1; sets are kept per swapchain image so an update
    // never races a frame still on the GPU.
    std::optional<FillBlur> fill_blur;
    vk::DescriptorSetLayout fill_blur_set_layout;
    vk::DescriptorPool fill_blur_pool;
    vk::DescriptorSets fill_blur_sets;
    bool fill_history_live = false;
    // Blur and Edge share an engine but run it at different fixed / slider
    // strengths, and the two engines keep separate histories; the cached
    // history is only valid for the mode and engine that produced it, so
    // a switch of either invalidates the newly selected engine's history.
    Settings::BackgroundFill fill_blur_last_mode = Settings::BackgroundFill::Off;
    int fill_blur_last_engine = 0;

    // The colour pipeline behind the Colour mode (edge-strip average +
    // temporal smoothing), created on first use. Its output is sampled
    // through the same descriptor set 1 as the blur pipeline's.
    std::optional<FillColour> fill_colour;
    bool fill_colour_history_live = false;

    // The fill's own sampler (bilinear, CLAMP_TO_EDGE) and its own set-0
    // descriptor sets for layer 0's present image. The fill must never use
    // a layer's own set or the present filter's sampler: CLAMP_TO_BORDER
    // samplers read opaque black at UV exactly 1.0. Sets are kept per
    // swapchain image, like fill_blur_sets.
    vk::Sampler fill_sampler;
    // The mip-capable variant (trilinear, full LOD range), used for
    // descriptor set 1 only when the MipLod blur engine produced the
    // output: the fill shader samples its mipmapped output there with an
    // explicit LOD.
    vk::Sampler fill_mip_sampler;
    vk::DescriptorPool fill_image_pool;
    vk::DescriptorSets fill_image_sets;

    // The native stereo pass's own pipeline and layout (present_stereo
    // shader): when StereoSBS is in the active post chain, one fullscreen
    // quad composites the eye pair across the whole window in place of the
    // fill quad and layer 0's quad. Set 0 is layer 0's present image, set 1
    // the depth paired with it; both are sampled through the fill sampler
    // (bilinear, CLAMP_TO_EDGE), never a layer's own set. Sets are kept per
    // swapchain image, like the fill's.
    vk::ShaderModule stereo_vertex_shader;
    vk::ShaderModule stereo_fragment_shader;
    vk::PipelineLayout stereo_pipeline_layout;
    vk::Pipeline stereo_pipeline;
    vk::DescriptorSetLayout stereo_depth_set_layout;
    vk::DescriptorPool stereo_image_pool;
    vk::DescriptorSets stereo_image_sets;
    vk::DescriptorPool stereo_depth_pool;
    vk::DescriptorSets stereo_depth_sets;

    // The overlay panels (common/overlay_panels.ixx): a straight-alpha quad each, composited on
    // top of the layers, for both the accelerated and the unaccelerated present paths.
    struct OverlayQuad {
        vk::Image image;
        vk::ImageView view;
        vk::DescriptorPool pool;
        vk::DescriptorSets sets;
        VkExtent2D extent{};
        std::uint64_t version = 0;
        bool ready = false;
        /// Staging buffers, used in turn: each is written again only once the GPU is past its
        /// last copy (normally no wait)
        std::array<vk::Buffer, 2> staging;
        std::array<std::size_t, 2> staging_size{};
        std::array<std::uint64_t, 2> staging_tick{};
        std::size_t next_staging = 0;
        /// The GPU tick that last drew the image: replaced only once the GPU is past it
        std::uint64_t used_tick = 0;
    };
    std::array<OverlayQuad, Common::OverlayPanelCount> overlays;
};

} // namespace Vulkan
