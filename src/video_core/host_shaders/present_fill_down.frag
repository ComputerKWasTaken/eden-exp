// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (binding = 0) uniform sampler2D color_texture;

// Downsample pass for the background fill's blur pipeline: renders the
// emulated image (through the layer's crop rect) into a small target with a
// gaussian blur in source space. The heavy lifting is the downsample itself;
// the taps widen the kernel so the upscaled result is creamy instead of the
// blocky output a single-pass blur at full resolution produces.
//   crop_rect: xy = top-left, zw = bottom-right of the emulated content
//              inside the source texture, in texture UV space.
//   params:    x = blur radius in source texels, yzw unused.
layout (push_constant) uniform DownConstants {
    vec4 crop_rect;
    vec4 params;
};

vec4 SampleGame(vec2 game_uv) {
    vec2 mirrored = 1.0 - abs(1.0 - mod(game_uv, 2.0));
    return texture(color_texture, crop_rect.xy + mirrored * (crop_rect.zw - crop_rect.xy));
}

void main() {
    vec2 uv = frag_tex_coord;
    vec2 content_size = vec2(textureSize(color_texture, 0)) * (crop_rect.zw - crop_rect.xy);
    vec2 texel = params.x / content_size;
    vec4 sum = SampleGame(uv) * 0.25;
    sum += SampleGame(uv + vec2(texel.x, 0.0)) * 0.125;
    sum += SampleGame(uv - vec2(texel.x, 0.0)) * 0.125;
    sum += SampleGame(uv + vec2(0.0, texel.y)) * 0.125;
    sum += SampleGame(uv - vec2(0.0, texel.y)) * 0.125;
    sum += SampleGame(uv + texel) * 0.0625;
    sum += SampleGame(uv - texel) * 0.0625;
    sum += SampleGame(uv + vec2(texel.x, -texel.y)) * 0.0625;
    sum += SampleGame(uv + vec2(-texel.x, texel.y)) * 0.0625;
    color = vec4(sum.rgb, 1.0);
}
