// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (set = 0, binding = 0) uniform sampler2D color_texture;

// The blur pipeline's output (FillBlur): the emulated image downsampled,
// blurred and temporally smoothed, in game space — (0, 0) is the emulated
// image's top-left, (1, 1) its bottom-right, with no crop to apply. Only
// sampled when params.w is 1 (Ambient / Blur Fill with the pipeline live).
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
//   params:     x = mode (Settings::BackgroundFill value, 1..6 here),
//               y = per-mode brightness, z = per-mode saturation,
//               w = 1 when blur_texture holds a live blur-pipeline result.
//   tuning:     user tuning as plain multipliers: x = blur strength,
//               y = brightness, z = saturation, w = seam blend width as a
//               fraction of the margin's size (0 = hard seam).
//   tuning2:    x = edge fade strength, y = fill opacity, z/w unused.
//   bg_color:   the renderer's background colour; opacity blends toward it.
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

const int MODE_AMBIENT = 1;
const int MODE_BLUR_FILL = 2;
const int MODE_MIRROR = 3;
const int MODE_EDGE_STRETCH = 4;
const int MODE_ADAPTIVE_COLOUR = 5;
const int MODE_GRADIENT = 6;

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
    vec2 texel = (radius_texels * tuning.x) / content_size;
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
    // Drives the seam blend, the edge fade, and the Gradient mode's reach.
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
    if (mode == MODE_MIRROR) {
        fill = BlurSample(source_uv, 3.0).rgb;
    } else if (mode == MODE_EDGE_STRETCH) {
        fill = BlurSample(clamp(source_uv, 0.0, 1.0), 1.5).rgb;
    } else if (mode == MODE_BLUR_FILL || mode == MODE_AMBIENT) {
        // The blur pipeline (downsample + gaussian + temporal smoothing)
        // replaces the single-pass 13-tap blur for these modes: same
        // mirrored extension past the edges, one bilinear sample. The
        // in-shader blur remains as a fallback if the pipeline is down.
        if (params.w > 0.5) {
            fill = texture(blur_texture, MirrorRepeat(source_uv)).rgb;
        } else if (mode == MODE_AMBIENT) {
            fill = BlurSample(source_uv, 64.0).rgb;
        } else {
            fill = BlurSample(source_uv, 24.0).rgb;
        }
    } else if (mode == MODE_ADAPTIVE_COLOUR) {
        // V1 approximation: average the nearest edge strip rather than a
        // whole-frame average, so each margin follows its own side.
        bool side_margin = uv.x < inner_rect.x || uv.x > inner_rect.z;
        fill = EdgeStripAverage(source_uv, !side_margin).rgb;
    } else if (mode == MODE_GRADIENT) {
        // Static alternative: the nearest edge strip's colour, fading to
        // the background colour across the margin. No image content, so
        // nothing in the margin can move. The edge fade slider is the
        // gradient's reach; the generic seam blend / edge fade below are
        // skipped for this mode (the fade here is the whole effect), so
        // this branch applies its own colour treatment and returns.
        bool side_margin = uv.x < inner_rect.x || uv.x > inner_rect.z;
        vec3 edge_colour = EdgeStripAverage(source_uv, !side_margin).rgb;
        edge_colour = ApplySaturation(edge_colour, params.z * tuning.z);
        edge_colour *= params.y * tuning.y;
        float reach = max(tuning2.x, 0.05);
        float f = pow(clamp(1.0 - d / reach, 0.0, 1.0), 1.6);
        fill = mix(bg_color.rgb, edge_colour, f);
        color = vec4(mix(bg_color.rgb, fill, tuning2.y), 1.0);
        return;
    } else {
        fill = SampleGame(MirrorRepeat(source_uv)).rgb;
    }

    // Seam blend: right at the emulated image's edge, crossfade from the
    // plain edge-extended image into the fill effect over tuning.w of the
    // margin, so the join reads as a continuation instead of a hard line.
    if (tuning.w > 0.0) {
        vec3 edge = SampleGame(clamp(source_uv, 0.0, 1.0)).rgb;
        fill = mix(edge, fill, clamp(d / tuning.w, 0.0, 1.0));
    }

    fill = ApplySaturation(fill, params.z * tuning.z);
    fill *= params.y * tuning.y;

    // Edge fade: darken toward the window edge so the margin recedes into
    // the bezel instead of ending at full brightness against it.
    fill *= 1.0 - tuning2.x * d;

    // Opacity: blend the finished fill toward the background colour.
    fill = mix(bg_color.rgb, fill, tuning2.y);

    color = vec4(fill, 1.0);
}
