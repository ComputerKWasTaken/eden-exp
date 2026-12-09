// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (binding = 0) uniform sampler2D new_texture;
layout (binding = 1) uniform sampler2D history_texture;

// Temporal blend for the background fill: mixes this frame's blurred image
// with the accumulated history, so the fill drifts toward the scene instead
// of tracking it. alpha is the weight of the new frame: 1 snaps to the
// current frame (no smoothing / history invalid), smaller values lag more.
layout (push_constant) uniform BlendConstants {
    vec4 params;
};

void main() {
    vec3 new_color = texture(new_texture, frag_tex_coord).rgb;
    vec3 history_color = texture(history_texture, frag_tex_coord).rgb;
    color = vec4(mix(history_color, new_color, params.x), 1.0);
}
