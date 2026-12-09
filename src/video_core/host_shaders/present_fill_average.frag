// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (binding = 0) uniform sampler2D color_texture;

// Average pass for the background fill's colour pipeline: renders a 4x1
// target holding one flat colour per side of the emulated image — texel 0
// left, 1 right, 2 top, 3 bottom. Each texel averages a strip along that
// side's edge: 48 taps along the edge by 8 taps across the strip depth.
// No mirroring: coordinates are clamped inside the image.
//   crop_rect: xy = top-left, zw = bottom-right of the emulated content
//              inside the source texture, in texture UV space.
//   params:    x = strip depth as a fraction of the content extent,
//              measured inward from the edge; yzw unused.
layout (push_constant) uniform AverageConstants {
    vec4 crop_rect;
    vec4 params;
};

vec4 SampleGame(vec2 game_uv) {
    vec2 uv = clamp(game_uv, 0.0, 1.0);
    return texture(color_texture, crop_rect.xy + uv * (crop_rect.zw - crop_rect.xy));
}

void main() {
    int side = int(frag_tex_coord.x * 4.0);
    float strip = params.x;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 48; i++) {
        float along = (float(i) + 0.5) / 48.0;
        for (int j = 0; j < 8; j++) {
            float across = (float(j) + 0.5) / 8.0 * strip;
            vec2 game_uv;
            if (side == 0) {
                game_uv = vec2(across, along);
            } else if (side == 1) {
                game_uv = vec2(1.0 - across, along);
            } else if (side == 2) {
                game_uv = vec2(along, across);
            } else {
                game_uv = vec2(along, 1.0 - across);
            }
            sum += SampleGame(game_uv).rgb;
        }
    }
    color = vec4(sum / (48.0 * 8.0), 1.0);
}
