// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (binding = 0) uniform sampler2D color_texture;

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
//   params:     x = mode (Settings::BackgroundFill value, 1..5 here),
//               y = brightness multiplier, z = desaturation amount, w = unused.
layout (push_constant) uniform FillConstants {
    vec4 inner_rect;
    vec4 crop_rect;
    vec4 params;
};

// Sample the emulated image at a coordinate in game space, where (0, 0) is
// the emulated image's top-left and (1, 1) its bottom-right, mapping through
// the layer's crop rect into real texture UVs. All fill maths happens in
// game space; this is the only place texture space appears.
vec4 SampleGame(vec2 game_uv) {
    return texture(color_texture, crop_rect.xy + game_uv * (crop_rect.zw - crop_rect.xy));
}

const int MODE_AMBIENT = 1;
const int MODE_BLUR_FILL = 2;
const int MODE_MIRROR = 3;
const int MODE_EDGE_STRETCH = 4;
const int MODE_ADAPTIVE_COLOUR = 5;

// Mirrored-repeat: fold a coordinate into [0, 1] as a triangle wave, so the
// image reflects at its edges instead of wrapping or clamping.
float MirrorRepeat(float x) {
    return 1.0 - abs(1.0 - mod(x, 2.0));
}

vec2 MirrorRepeat(vec2 uv) {
    return vec2(MirrorRepeat(uv.x), MirrorRepeat(uv.y));
}

// 13-tap gaussian blur around uv (game space). step is in source texels of
// the cropped content; the mirrored sampling keeps taps that fall outside
// the image on reflected content.
vec4 BlurSample(vec2 uv, float radius_texels) {
    vec2 content_size = vec2(textureSize(color_texture, 0)) * (crop_rect.zw - crop_rect.xy);
    vec2 texel = radius_texels / content_size;
    vec4 sum = SampleGame(MirrorRepeat(uv)) * 0.25;
    sum += SampleGame(MirrorRepeat(uv + vec2(texel.x, 0.0))) * 0.125;
    sum += SampleGame(MirrorRepeat(uv - vec2(texel.x, 0.0))) * 0.125;
    sum += SampleGame(MirrorRepeat(uv + vec2(0.0, texel.y))) * 0.125;
    sum += SampleGame(MirrorRepeat(uv - vec2(0.0, texel.y))) * 0.125;
    sum += SampleGame(MirrorRepeat(uv + texel)) * 0.0625;
    sum += SampleGame(MirrorRepeat(uv - texel)) * 0.0625;
    sum += SampleGame(MirrorRepeat(uv + vec2(texel.x, -texel.y))) * 0.0625;
    sum += SampleGame(MirrorRepeat(uv + vec2(-texel.x, texel.y))) * 0.0625;
    return sum;
}

// Average of taps along one edge strip of the source image (Adaptive Colour).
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

vec3 Desaturate(vec3 c, float amount) {
    float luma = dot(c, vec3(0.299, 0.587, 0.114));
    return mix(c, vec3(luma), amount);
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

    int mode = int(params.x + 0.5);
    vec3 fill;
    if (mode == MODE_MIRROR) {
        fill = BlurSample(source_uv, 3.0).rgb;
    } else if (mode == MODE_EDGE_STRETCH) {
        fill = BlurSample(clamp(source_uv, 0.0, 1.0), 1.5).rgb;
    } else if (mode == MODE_BLUR_FILL) {
        fill = BlurSample(source_uv, 24.0).rgb;
    } else if (mode == MODE_AMBIENT) {
        // TODO(phase 2): sample a persistent, temporally smoothed history
        // texture here (history = mix(history, frame, ~0.07) per frame) so
        // the glow lags the scene like YouTube's Ambient Mode. V1 is
        // spatial-only: a much heavier blur, dimmed and desaturated.
        fill = Desaturate(BlurSample(source_uv, 64.0).rgb, params.z);
    } else if (mode == MODE_ADAPTIVE_COLOUR) {
        // V1 approximation: average the nearest edge strip rather than a
        // whole-frame average, so each margin follows its own side.
        bool side_margin = uv.x < inner_rect.x || uv.x > inner_rect.z;
        fill = EdgeStripAverage(source_uv, !side_margin).rgb;
    } else {
        fill = SampleGame(MirrorRepeat(source_uv)).rgb;
    }

    color = vec4(fill * params.y, 1.0);
}
