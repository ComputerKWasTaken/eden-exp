// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <optional>
#include <variant>

#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/renderer_vulkan/present/fsr.h"
#include "video_core/renderer_vulkan/present/sgsr.h"
#include "video_core/renderer_vulkan/present/fxaa.h"
#ifdef HAS_RESHADE
#include "video_core/renderer_vulkan/present/post_process.h"
#endif
#include "video_core/renderer_vulkan/present/smaa.h"

import common;
import common.settings;
import common.nvnflinger;
import common.frontend;

struct PresentFilters;

namespace Tegra {
struct FramebufferConfig;
}

namespace Vulkan {

class AntiAliasPass;
class Device;
class MemoryAllocator;
struct PresentPushConstants;
class RasterizerVulkan;
class Scheduler;

class Layer final {
public:
    explicit Layer(const Device& device, MemoryAllocator& memory_allocator, Scheduler& scheduler,
                   Tegra::MaxwellDeviceMemoryManager& device_memory, size_t image_count,
                   VkExtent2D output_size, VkDescriptorSetLayout layout,
                   const PresentFilters& filters);
    ~Layer();

    void ConfigureDraw(const Device& device, PresentPushConstants* out_push_constants,
                       VkDescriptorSet* out_descriptor_set, RasterizerVulkan& rasterizer,
                       VkSampler sampler, size_t image_index,
                       const Tegra::FramebufferConfig& framebuffer,
                       const Layout::FramebufferLayout& layout);

    // The crop rect applied by the most recent ConfigureDraw, in texture UV
    // space (after any FSR/SGSR pass resets it to the full texture). The
    // background fill pass samples the same image and needs the same mapping.
    const Common::Rectangle<f32>& GetCropRect() const {
        return crop_rect;
    }

    // The image and view the most recent ConfigureDraw settled on (after any
    // anti-alias / upscaling passes). The background fill's blur pipeline
    // samples this same image.
    VkImage GetPresentImage() const {
        return present_image;
    }
    VkImageView GetPresentImageView() const {
        return present_image_view;
    }

    // StereoSBS state for the native stereo present pass: whether the effect
    // is in the active post chain, and the uniform values its chain entry
    // carries (defaults mirror StereoSBS.fx). When active, WindowAdaptPass
    // composites the eye pair across the full window itself and stands the
    // background fill down; the fx pass in the chain is skipped.
    struct StereoParams {
        bool active{};
        f32 separation{0.02f};
        f32 convergence{0.0f};
        f32 depth_curve{1.0f};
        bool reverse_depth{};
        bool swap_eyes{};
        bool debug_depth{};
    };

    bool IsStereoActive() const {
        return stereo_params.active;
    }
    const StereoParams& GetStereoParams() const {
        return stereo_params;
    }

    // The depth view paired with the presented frame — the same view the
    // post chain's DEPTH semantic receives — or VK_NULL_HANDLE when the
    // frame has none.
    VkImageView GetPresentDepthView() const {
        return present_depth_view;
    }

private:
    void CreateDescriptorPool(const Device& device);
    void CreateDescriptorSets(const Device& device, VkDescriptorSetLayout layout);
    void CreateStagingBuffer(const Device& device, const Tegra::FramebufferConfig& framebuffer);
    void CreateRawImages(const Device& device, const Tegra::FramebufferConfig& framebuffer);

    void RefreshResources(const Device& device, const Tegra::FramebufferConfig& framebuffer);
    void SetAntiAliasPass(const Device& device);
#ifdef HAS_RESHADE
    void SetPostProcessPass(const Device& device, bool is_applet);
#endif
    void RefreshStereoParams(bool is_applet);
    void ReleaseRawImages();

    u64 CalculateBufferSize(const Tegra::FramebufferConfig& framebuffer) const;
    u64 GetRawImageOffset(const Tegra::FramebufferConfig& framebuffer, size_t image_index) const;

    void SetMatrixData(const Device& device, PresentPushConstants& data, const Layout::FramebufferLayout& layout) const;
    void SetVertexData(const Device& device, PresentPushConstants& data, const Layout::FramebufferLayout& layout, const Common::Rectangle<f32>& crop) const;
    void UpdateDescriptorSet(const Device& device, VkImageView image_view, VkSampler sampler, size_t image_index);
    void UpdateRawImage(const Tegra::FramebufferConfig& framebuffer, size_t image_index);

private:
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    Tegra::MaxwellDeviceMemoryManager& device_memory;
    const PresentFilters& filters;
    const size_t image_count{};
    vk::DescriptorPool descriptor_pool{};
    vk::DescriptorSets descriptor_sets{};

    vk::Buffer buffer{};
    std::vector<vk::Image> raw_images{};
    std::vector<vk::ImageView> raw_image_views{};
    u32 raw_width{};
    u32 raw_height{};
    Service::android::PixelFormat pixel_format{};

    Settings::AntiAliasing anti_alias_setting{};
    std::variant<std::monostate, FXAA, SMAA> anti_alias{};
    std::variant<std::monostate, SGSR, FSR> sr_filter{};
#ifdef HAS_RESHADE
    std::optional<PostProcessChain> post_process{};
    u64 post_process_generation{};
    bool post_process_enabled{};
    VkExtent2D post_process_extent{};
#endif
    std::vector<u64> resource_ticks{};
    Common::Rectangle<f32> crop_rect{0.0f, 0.0f, 1.0f, 1.0f};
    VkImage present_image{};
    VkImageView present_image_view{};
    VkImageView present_depth_view{};
    StereoParams stereo_params{};
};

} // namespace Vulkan
