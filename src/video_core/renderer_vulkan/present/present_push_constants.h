// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

import common.types;

namespace Vulkan {

struct ScreenRectVertex {
    ScreenRectVertex() = default;
    explicit ScreenRectVertex(f32 x, f32 y, f32 u, f32 v) : position{{x, y}}, tex_coord{{u, v}} {}

    std::array<f32, 2> position;
    std::array<f32, 2> tex_coord;
};

static inline std::array<f32, 4 * 4> MakeOrthographicMatrix(f32 width, f32 height) {
    // clang-format off
    return { 2.f / width, 0.f,          0.f, 0.f,
             0.f,         2.f / height, 0.f, 0.f,
             0.f,         0.f,          1.f, 0.f,
            -1.f,        -1.f,          0.f, 1.f};
    // clang-format on
}

struct PresentPushConstants {
    std::array<f32, 4 * 4> modelview_matrix;
    std::array<ScreenRectVertex, 4> vertices;
};

static_assert(sizeof(PresentPushConstants) <= 128, "Push constants are too large");

// Push constants for the background fill pass (present_fill.frag). The fill
// pipeline has its own pipeline layout, so this fragment-stage block does not
// share the 128 bytes above: inner_rect holds the emulated image's rect in
// window UV space (xy = top-left, zw = bottom-right), crop_rect holds layer
// 0's crop in texture UV space (xy = top-left, zw = bottom-right), and params
// holds the Settings::BackgroundFill mode in x, a brightness multiplier in y,
// a saturation factor in z, and w flags whether the fill pipeline's texture
// (descriptor set 1) holds a live result. tuning holds the user tuning
// settings as plain multipliers: x = the MipLod blur engine's LOD (unused
// by the Single engine), y = brightness, z = saturation, w unused.
// tuning2 holds x = edge fade strength, y = 1 when the MipLod engine
// produced descriptor set 1 (0 for the Single engine), zw unused.
// bg_color is the renderer's background colour (currently unused
// by the shader).
struct FillPushConstants {
    std::array<f32, 4> inner_rect;
    std::array<f32, 4> crop_rect;
    std::array<f32, 4> params;
    std::array<f32, 4> tuning;
    std::array<f32, 4> tuning2;
    std::array<f32, 4> bg_color;
};

static_assert(sizeof(FillPushConstants) == 96, "Fill push constants must be 96 bytes");

// Push constants for the native stereo pass (present_stereo.frag), which
// composites the StereoSBS eye pair across the full window when that effect
// is in the active post chain. crop_rect holds layer 0's crop in texture UV
// space (xy = top-left, zw = bottom-right), params holds the effect's
// Separation, Convergence and Depth Curve uniforms plus w = 1 when a paired
// depth buffer is bound, and flags holds the Reverse Depth, Swap Eyes and
// Debug: Show Depth booleans as 0.0 / 1.0 (w unused).
struct StereoPushConstants {
    std::array<f32, 4> crop_rect;
    std::array<f32, 4> params;
    std::array<f32, 4> flags;
};

static_assert(sizeof(StereoPushConstants) == 48, "Stereo push constants must be 48 bytes");

} // namespace Vulkan
