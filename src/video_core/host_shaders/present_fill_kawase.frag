// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (binding = 0) uniform sampler2D color_texture;

// One pass of a dual-Kawase blur chain (the Balanced / Quality tiers of the
// background fill's blur pipeline). The chain downsamples through shrinking
// targets with the down kernel, then upsamples back with the up kernel; the
// result is a smooth, streak-free blur at a fraction of a full-res cost.
//   crop_rect: xy = top-left, zw = bottom-right of the emulated content in
//              the source texture. Only the first pass (from the game image)
//              has a real crop; chain-internal passes pass {0, 0, 1, 1}.
//   params:    x = offset scale (the blur strength), y = 0 down / 1 up.
layout (push_constant) uniform KawaseConstants {
    vec4 crop_rect;
    vec4 params;
};

vec4 SampleSource(vec2 uv) {
    vec2 mirrored = 1.0 - abs(1.0 - mod(uv, 2.0));
    return texture(color_texture, crop_rect.xy + mirrored * (crop_rect.zw - crop_rect.xy));
}

void main() {
    vec2 uv = frag_tex_coord;
    vec2 halfpixel = 0.5 / vec2(textureSize(color_texture, 0)) * params.x;
    vec4 sum;
    if (params.y < 0.5) {
        // Downsample: centre weighted 4, four diagonal taps at halfpixel.
        sum = SampleSource(uv) * 4.0;
        sum += SampleSource(uv + vec2(-halfpixel.x, -halfpixel.y));
        sum += SampleSource(uv + vec2(halfpixel.x, -halfpixel.y));
        sum += SampleSource(uv + vec2(-halfpixel.x, halfpixel.y));
        sum += SampleSource(uv + vec2(halfpixel.x, halfpixel.y));
        sum /= 8.0;
    } else {
        // Upsample: eight taps, cardinals at 2x halfpixel weighted 1,
        // diagonals at halfpixel weighted 2.
        sum = SampleSource(uv + vec2(-halfpixel.x * 2.0, 0.0));
        sum += SampleSource(uv + vec2(-halfpixel.x, halfpixel.y)) * 2.0;
        sum += SampleSource(uv + vec2(0.0, halfpixel.y * 2.0));
        sum += SampleSource(uv + vec2(halfpixel.x, halfpixel.y)) * 2.0;
        sum += SampleSource(uv + vec2(halfpixel.x * 2.0, 0.0));
        sum += SampleSource(uv + vec2(halfpixel.x, -halfpixel.y)) * 2.0;
        sum += SampleSource(uv + vec2(0.0, -halfpixel.y * 2.0));
        sum += SampleSource(uv + vec2(-halfpixel.x, -halfpixel.y)) * 2.0;
        sum /= 12.0;
    }
    color = vec4(sum.rgb, 1.0);
}
