// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#version 460 core

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

// The presented game image (post anti-aliasing / post chain / upscaling), in
// texture space. The emulated content can occupy only a sub-rect of it; the
// crop rect below maps game space into it.
layout (set = 0, binding = 0) uniform sampler2D color_texture;

// The depth buffer paired with the presented frame by the texture cache, in
// the same texture space as the colour image: both cover the emulated
// framebuffer, so the same crop maps game space into either. Bound to the
// colour image as a dummy when no depth was paired (params.w is then 0 and
// the pair comes out flat).
layout (set = 1, binding = 0) uniform sampler2D depth_texture;

// Stereo parameters, pushed per frame by WindowAdaptPass from the StereoSBS
// chain entry's uniform values (see StereoSBS.fx, which remains the settings
// definition; the Vulkan chain skips its fx pass and this pass renders the
// effect natively, in window space, where the pair can take the full output
// width and the background fill can stand down).
//   crop_rect: xy = top-left, zw = bottom-right of the emulated content
//              inside the sampled textures, in texture UV space.
//   params:    x = Separation, y = Convergence, z = Depth Curve — the fx
//              uniforms of the same names — w = 1 when depth_texture holds
//              a real paired depth buffer.
//   flags:     x = Reverse Depth, y = Swap Eyes, z = Debug: Show Depth,
//              w unused. Booleans travel as 0.0 / 1.0.
layout (push_constant) uniform StereoConstants {
    vec4 crop_rect;
    vec4 params;
    vec4 flags;
};

// Map a coordinate in game space, where (0, 0) is the emulated image's
// top-left and (1, 1) its bottom-right, into texture UV space through the
// crop rect. All stereo maths happens in game space; this is the only place
// texture space appears.
vec2 CropMap(vec2 game_uv) {
    return crop_rect.xy + game_uv * (crop_rect.zw - crop_rect.xy);
}

void main() {
    // frag_tex_coord spans the whole window: (0, 0) is its top-left.
    vec2 win_uv = frag_tex_coord;

    // Debug view: the paired depth across the full window, one image, so the
    // selected depth candidate can be judged before the 3D is. A flat or
    // noisy picture means the wrong buffer is selected.
    if (flags.z > 0.5) {
        float raw = params.w > 0.5 ? texture(depth_texture, CropMap(win_uv)).r : 0.0;
        color = vec4(vec3(raw), 1.0);
        return;
    }

    // Each half of the window holds the full game frame as seen by one eye:
    // the pair is laid out across the entire output width rather than inside
    // the game's own frame area, so the pillarbox margins a game leaves are
    // spent on the pair instead of on fill. The left half carries the right
    // eye (and the right half the left eye) so the pair fuses when viewed
    // cross-eyed; Swap Eyes flips the arrangement for parallel viewing.
    float side = step(0.5, win_uv.x);
    vec2 game_uv = vec2(win_uv.x * 2.0 - side, win_uv.y);

    float raw_depth = params.w > 0.5 ? texture(depth_texture, CropMap(game_uv)).r : 0.0;

    // Depth exactly 0.0 means the pixel was never written (skyboxes, clears):
    // it carries no geometry, so it gets no disparity. Without a paired
    // depth buffer at all, raw_depth stays 0 and the pair is flat.
    float closeness = flags.x > 0.5 ? raw_depth : 1.0 - raw_depth;
    closeness = pow(clamp(closeness, 0.0, 1.0), params.z);
    float disparity = raw_depth <= 0.0 ? 0.0 : (closeness - params.y) * params.x;

    float eye = side < 0.5 ? 1.0 : -1.0;
    if (flags.y > 0.5) {
        eye = -eye;
    }

    // The displaced sample is clamped to the game frame before the crop map
    // is applied, so a shifted eye view can only ever read the content's own
    // edge texels — never the texture surround, never a neighbour eye, never
    // black. The borders of each eye smear by at most the disparity itself
    // instead of streaking across the pair.
    vec2 sample_uv = game_uv + vec2(eye * disparity, 0.0);
    sample_uv = clamp(sample_uv, vec2(0.0), vec2(1.0));

    color = texture(color_texture, CropMap(sample_uv));
}
