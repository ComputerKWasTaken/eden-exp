// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) out vec2 frag_tex_coord;

// Fullscreen quad for the background fill pass, generated from the vertex index
// alone (triangle strip, same corner order as the present quads). No vertex
// push constants: the fragment shader gets everything it needs from its own
// push constant block and the window-space UV produced here.
void main() {
    vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2)) * 0.5;
    frag_tex_coord = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
