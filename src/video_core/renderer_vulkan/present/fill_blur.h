// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>
#include <vector>

#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;

// The background fill's blur pipelines. Two engines sit behind this one
// entry point, each with its own targets, history, and descriptor pool,
// created only when first selected:
// - Single: the proven v3.3 pipeline. The emulated image is rendered into
//   a 1/8-size target with a single downsample pass, then temporally
//   blended at that resolution.
// - MipLod: the prototype. The emulated image is blended into a
//   full-resolution history image, a mip pyramid is generated from it, and
//   WindowAdaptPass samples the result with an explicit LOD, so the blur
//   strength is the LOD and trilinear filtering interpolates between
//   levels.
// WindowAdaptPass dispatches per frame on the engine setting and
// invalidates an engine's history when it is newly selected, so a switch
// never samples the other engine's (or an older frame's) result.
class FillBlur final {
public:
    enum class Engine {
        Single,
        MipLod,
    };

    explicit FillBlur(const Device& device, MemoryAllocator& memory_allocator);
    ~FillBlur();

    // Deepest LOD the caller can ask the MipLod engine for: its pyramid's
    // level cap minus one. textureLod clamps to the levels a smaller
    // image actually has.
    static constexpr u32 MAX_MIP_LEVELS = 8;

    // Runs the Single engine for this frame and returns its smoothed
    // image view. content_extent is the emulated image's size in window
    // pixels (it sizes the targets). strength is the blur radius in
    // source texels. alpha is the weight of the new frame in the temporal
    // blend (1 = no smoothing).
    VkImageView DrawSingle(const Device& device, Scheduler& scheduler, size_t image_index,
                           VkImage source_image, VkImageView source_image_view,
                           VkExtent2D content_extent, const Common::Rectangle<f32>& crop_rect,
                           f32 strength, f32 alpha);

    // Runs the MipLod engine for this frame and returns the smoothed
    // image's full-pyramid view. The LOD is chosen by the caller when it
    // samples that view; alpha has the same meaning as in DrawSingle.
    VkImageView DrawMipLod(const Device& device, Scheduler& scheduler, size_t image_index,
                           VkImage source_image, VkImageView source_image_view,
                           VkExtent2D content_extent, const Common::Rectangle<f32>& crop_rect,
                           f32 alpha);

    // Drops one engine's temporal history, if that engine exists. Called
    // when the engine is newly selected or after a gap in its use.
    void InvalidateHistory(Engine engine);

private:
    struct SingleEngine {
        explicit SingleEngine(const Device& device, MemoryAllocator& memory_allocator);
        ~SingleEngine();

        VkImageView Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                         VkImage source_image, VkImageView source_image_view,
                         VkExtent2D content_extent, const Common::Rectangle<f32>& crop_rect,
                         f32 strength, f32 alpha);

        void CreateTargets(const Device& device, Scheduler& scheduler,
                           VkExtent2D content_extent);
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
        vk::ShaderModule blend_shader;
        vk::RenderPass render_pass;
        vk::DescriptorSetLayout single_layout;
        vk::DescriptorSetLayout blend_layout;
        vk::PipelineLayout down_pipeline_layout;
        vk::PipelineLayout blend_pipeline_layout;
        vk::Pipeline down_pipeline;
        vk::Pipeline blend_pipeline;
        vk::DescriptorPool descriptor_pool;
        vk::DescriptorSets source_sets;
        vk::DescriptorSets chain_sets;
        vk::DescriptorSets blend_sets;

        struct Target {
            vk::Image image;
            vk::ImageView view;
            vk::Framebuffer framebuffer;
            VkExtent2D extent{};
        };
        // The single downsample target, at 1/8 of the content extent.
        std::vector<Target> chain;
        std::array<Target, 2> history_targets;
        VkExtent2D config_content{};
        size_t history_index = 0;
        bool history_valid = false;
        std::uint64_t used_tick = 0;
    };

    struct MipEngine {
        explicit MipEngine(const Device& device, MemoryAllocator& memory_allocator);
        ~MipEngine();

        VkImageView Draw(const Device& device, Scheduler& scheduler, size_t image_index,
                         VkImage source_image, VkImageView source_image_view,
                         VkExtent2D content_extent, const Common::Rectangle<f32>& crop_rect,
                         f32 alpha);

        void CreateTargets(const Device& device, Scheduler& scheduler,
                           VkExtent2D content_extent);
        void UpdateSourceDescriptorSet(const Device& device, VkImageView source_image_view,
                                       size_t image_index);
        void UpdateBlendDescriptorSets(const Device& device);
        void UpdateMipDescriptorSets(const Device& device);

        MemoryAllocator& memory_allocator;

        static constexpr VkFormat FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
        static constexpr size_t MAX_IMAGE_INDEX = 8;
        static constexpr u32 MAX_MIP_LEVELS = FillBlur::MAX_MIP_LEVELS;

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
        vk::DescriptorSets source_sets;
        // One bank of pyramid-generation source sets per history image, so
        // a bank is never rewritten while a frame using it is in flight.
        std::array<vk::DescriptorSets, 2> mip_sets;
        vk::DescriptorSets blend_sets;

        struct Target {
            vk::Image image;
            vk::ImageView view;
            vk::Framebuffer framebuffer;
            VkExtent2D extent{};
        };
        // This frame's emulated image, resampled into game space at full
        // content resolution: the temporal blend's input.
        Target frame_target;

        // A history image and its mip pyramid: level_views[i] /
        // level_framebuffers[i] address level i on its own (render
        // targets and pyramid sources), full_view addresses every level
        // (the sampled result, and the blend's history read — its sampler
        // clamps to LOD 0).
        struct MipTarget {
            vk::Image image;
            vk::ImageView full_view;
            std::vector<vk::ImageView> level_views;
            std::vector<vk::Framebuffer> level_framebuffers;
            std::vector<VkExtent2D> level_extents;
        };
        std::array<MipTarget, 2> history_targets;
        u32 mip_levels = 1;
        VkExtent2D config_content{};
        size_t history_index = 0;
        bool history_valid = false;
        std::uint64_t used_tick = 0;
    };

    MemoryAllocator& memory_allocator;
    std::optional<SingleEngine> single_engine;
    std::optional<MipEngine> mip_engine;
};

} // namespace Vulkan
