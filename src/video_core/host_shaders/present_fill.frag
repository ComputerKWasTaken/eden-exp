// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (set = 0, binding = 0) uniform sampler2D color_texture;

// The active fill pipeline's output, temporally smoothed, with no crop to
// apply. For Blur and Edge this is FillBlur's texture, in game space —
// (0, 0) is the emulated image's top-left, (1, 1) its bottom-right. The
// Single engine's texture is its 1/8-size smoothed image, sampled plainly;
// the MipLod engine's is a mip pyramid, sampled with the explicit LOD in
// tuning.x, so the blur strength is the pyramid depth. tuning2.y says
// which engine produced the texture. For Colour it is FillColour's 4x1
// target: one flat colour per side (left, right, top, bottom). Only
// sampled when params.w is 1 (a fill pipeline ran this frame).
layout (set = 1, binding = 0) uniform sampler2D blur_texture;

// Background fill parameters, pushed per frame by WindowAdaptPass. This is a
// fragment-stage block of its own: the vertex PresentPushConstants used by the
// layer quads already fill the 128-byte Vulkan push constant minimum.
//   inner_rect: xy = top-left, zw = bottom-right of the emulated image, in
//               window UV space. The margins are everything outside it.
//   crop_rect:  xy = top-left, zw = bottom-right of the emulated content
//               inside the sampled texture, in texture UV space. The guest
//               framebuffer can sit inside a larger texture; the layer quad
//               applies this crop and the fill must apply it too, or it
//               samples the stale/uninitialised surround.
//   params:     x = mode (Settings::BackgroundFill value, 1..3 here),
//               y = brightness base, z = saturation base — both always 1,
//               so the tuning multipliers are the exact effective values,
//               w = 1 when blur_texture holds a live fill-pipeline result.
//   tuning:     user tuning as plain multipliers: x = mip LOD into
//               blur_texture for the Blur / Edge modes (MipLod engine
//               only), y = brightness, z = saturation, w unused.
//   tuning2:    x = edge fade strength, y = 1 when blur_texture came from
//               the MipLod engine, zw unused.
//   bg_color:   the renderer's background colour.
layout (push_constant) uniform FillConstants {
    vec4 inner_rect;
    vec4 crop_rect;
    vec4 params;
    vec4 tuning;
    vec4 tuning2;
    vec4 bg_color;
};

// Sample the emulated image at a coordinate in game space, where (0, 0) is
// the emulated image's top-left and (1, 1) its bottom-right, mapping through
// the layer's crop rect into real texture UVs. All fill maths happens in
// game space; this is the only place texture space appears.
vec4 SampleGame(vec2 game_uv) {
    return texture(color_texture, crop_rect.xy + game_uv * (crop_rect.zw - crop_rect.xy));
}

// Sample FillBlur's output at a game-space coordinate: with an explicit
// LOD when the MipLod engine produced it, plainly for the Single engine's
// single-level texture.
vec4 SampleBlurTexture(vec2 game_uv) {
    if (tuning2.y > 0.5) {
        return textureLod(blur_texture, game_uv, tuning.x);
    }
    return texture(blur_texture, game_uv);
}

const int MODE_BLUR = 1;
const int MODE_EDGE = 2;
const int MODE_COLOUR = 3;

// Mirrored-repeat: fold a coordinate into [0, 1] as a triangle wave, so the
// image reflects at its edges instead of wrapping or clamping.
float MirrorRepeat(float x) {
    return 1.0 - abs(1.0 - mod(x, 2.0));
}

vec2 MirrorRepeat(vec2 uv) {
    return vec2(MirrorRepeat(uv.x), MirrorRepeat(uv.y));
}

// Average of taps along one edge strip of the source image (the Edge and
// Colour fallback when no fill pipeline ran).
// horizontal = true averages along the top/bottom edge, varying with uv.x;
// false averages along the left/right edge, varying with uv.y.
vec4 EdgeStripAverage(vec2 source_uv, bool horizontal) {
    vec4 sum = vec4(0.0);
    for (int i = 0; i < 9; i++) {
        float t = float(i) / 8.0;
        vec2 tap = horizontal ? vec2(t, clamp(source_uv.y, 0.0, 1.0))
                              : vec2(clamp(source_uv.x, 0.0, 1.0), t);
        // Sample densely around the varying coordinate too, so the strip
        // follows the scene near this fragment instead of the whole edge.
        tap = mix(tap, clamp(source_uv, 0.0, 1.0), 0.35);
        sum += SampleGame(tap);
    }
    return sum / 9.0;
}

vec3 ApplySaturation(vec3 c, float saturation) {
    float luma = dot(c, vec3(0.299, 0.587, 0.114));
    return mix(vec3(luma), c, saturation);
}

void main() {
    vec2 uv = frag_tex_coord;
    // Source UV: where this window fragment would sample the emulated image
    // if the image's rect extended across the whole window at the same scale.
    // This is game space; SampleGame maps it through the layer's crop rect.
    vec2 source_uv = (uv - inner_rect.xy) / (inner_rect.zw - inner_rect.xy);

    // Inside the emulated image, sample plainly; the layer quad drawn after
    // this pass covers the area with the real (filtered) image anyway.
    if (all(greaterThanEqual(uv, inner_rect.xy)) && all(lessThanEqual(uv, inner_rect.zw))) {
        color = vec4(SampleGame(source_uv).rgb, 1.0);
        return;
    }

    // Distance from the seam into the margin, as a fraction of that
    // margin's size: 0 at the emulated image's edge, 1 at the window edge.
    // Drives the edge fade.
    float d = 1.0;
    if (uv.x < inner_rect.x) {
        d = min(d, (inner_rect.x - uv.x) / max(inner_rect.x, 1e-5));
    }
    if (uv.x > inner_rect.z) {
        d = min(d, (uv.x - inner_rect.z) / max(1.0 - inner_rect.z, 1e-5));
    }
    if (uv.y < inner_rect.y) {
        d = min(d, (inner_rect.y - uv.y) / max(inner_rect.y, 1e-5));
    }
    if (uv.y > inner_rect.w) {
        d = min(d, (uv.y - inner_rect.w) / max(1.0 - inner_rect.w, 1e-5));
    }

    int mode = int(params.x + 0.5);
    vec3 fill;
    if (mode == MODE_EDGE) {
        // Edge: an edge-clamped sample of the smoothed blur texture, so
        // each margin bands along its own side's edge — the scene's edges
        // continue into the margin with no reflection — and the temporal
        // smoothing damps its flicker. Without the pipeline, fall back to
        // averaging the edge strip directly.
        if (params.w > 0.5) {
            fill = SampleBlurTexture(clamp(source_uv, 0.0, 1.0)).rgb;
        } else {
            bool side_margin = uv.x < inner_rect.x || uv.x > inner_rect.z;
            fill = EdgeStripAverage(source_uv, !side_margin).rgb;
        }
    } else if (mode == MODE_COLOUR) {
        // Colour: one flat colour per side, from FillColour's 4x1 target —
        // the rough average of that side's edge strip, temporally smoothed
        // so the colour drifts instead of flickering. Only one letterbox
        // orientation exists at a time, so the side checks cannot collide:
        // side margins win where they exist, top/bottom otherwise. Without
        // the pipeline, fall back to averaging the edge strip directly.
        if (params.w > 0.5) {
            int side;
            if (uv.x < inner_rect.x) {
                side = 0;
            } else if (uv.x > inner_rect.z) {
                side = 1;
            } else if (uv.y < inner_rect.y) {
                side = 2;
            } else {
                side = 3;
            }
            fill = texture(blur_texture, vec2((float(side) + 0.5) / 4.0, 0.5)).rgb;
        } else {
            bool side_margin = uv.x < inner_rect.x || uv.x > inner_rect.z;
            fill = EdgeStripAverage(source_uv, !side_margin).rgb;
        }
    } else {
        // Blur: the mirrored image, blurred by the pipeline when the blur
        // strength is above zero (params.w), sharp when it is not — at 0%
        // this mode is the old Mirror, reflection for reflection.
        if (params.w > 0.5) {
            fill = SampleBlurTexture(MirrorRepeat(source_uv)).rgb;
        } else {
            fill = SampleGame(MirrorRepeat(source_uv)).rgb;
        }
    }

    fill = ApplySaturation(fill, params.z * tuning.z);
    fill *= params.y * tuning.y;

    // Edge fade: darken toward the window edge so the margin recedes into
    // the bezel instead of ending at full brightness against it.
    fill *= 1.0 - tuning2.x * d;

    color = vec4(fill, 1.0);
}
