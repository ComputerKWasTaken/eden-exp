// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (binding = 0) uniform sampler2D color_texture;

// Separable gaussian pass for the background fill's blur pipeline: one
// axis of a true gaussian whose weights are computed from sigma, run
// twice (horizontal, then vertical) at the tier's base resolution.
// Scaling sigma scales the blur itself, monotonically across the whole
// strength range; the earlier approach — respacing a fixed 9-tap tent
// kernel — saturated almost immediately and left sampling gaps at wide
// spacings, which showed up as blockiness and frame-to-frame flicker.
//   crop_rect: unused, kept so the push layout matches the down pass;
//              internal passes always sample the full input.
//   params:    x = sigma in input texels, y = axis (0 = horizontal,
//              1 = vertical), zw unused.
layout (push_constant) uniform GaussConstants {
    vec4 crop_rect;
    vec4 params;
};

// Taps reach 3 * sigma; sigma is capped at 8 input texels, far past the
// point where the base-resolution image has any detail left to lose.
const int MAX_RADIUS = 24;

void main() {
    vec2 texel = 1.0 / vec2(textureSize(color_texture, 0));
    float sigma = clamp(params.x, 0.0, float(MAX_RADIUS) / 3.0);
    if (sigma <= 0.0) {
        color = vec4(texture(color_texture, frag_tex_coord).rgb, 1.0);
        return;
    }
    vec2 step = params.y < 0.5 ? vec2(texel.x, 0.0) : vec2(0.0, texel.y);
    int radius = int(ceil(3.0 * sigma));
    vec3 sum = vec3(0.0);
    float weight_sum = 0.0;
    for (int i = -MAX_RADIUS; i <= MAX_RADIUS; ++i) {
        if (abs(i) > radius) {
            continue;
        }
        float t = float(i) / sigma;
        float w = exp(-0.5 * t * t);
        sum += texture(color_texture, frag_tex_coord + step * float(i)).rgb * w;
        weight_sum += w;
    }
    color = vec4(sum / weight_sum, 1.0);
}
